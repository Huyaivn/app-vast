import asyncio
import base64
import json
import logging
import os
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("z-image-turbo-api")

SCRIPT_DIR = Path(__file__).resolve().parent
RUNTIME_ENV_PATH = Path(os.getenv("ZIMAGE_RUNTIME_ENV", str(SCRIPT_DIR / "runtime.env")))


def load_runtime_env(path: Path) -> None:
	if not path.exists():
		return
	for raw_line in path.read_text(encoding="utf-8").splitlines():
		line = raw_line.strip()
		if not line.startswith("export ") or "=" not in line:
			continue
		assignment = line[len("export "):]
		key, value = assignment.split("=", 1)
		key = key.strip()
		value = value.strip()
		if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
			value = value[1:-1]
		os.environ.setdefault(key, value)


load_runtime_env(RUNTIME_ENV_PATH)

WORKSPACE_ROOT = Path(os.getenv("ZIMAGE_WORKSPACE_ROOT", "/workspace/z-image-turbo-sdcpp"))
MODEL_ROOT = Path(os.getenv("ZIMAGE_MODEL_ROOT", "/workspace/models/z-image-turbo-gguf"))
SDCPP_DIR = Path(os.getenv("ZIMAGE_SDCPP_DIR", "/workspace/stable-diffusion.cpp"))
SDCPP_BINARY = Path(os.getenv("ZIMAGE_SDCPP_BINARY", str(SDCPP_DIR / "build" / "bin" / "sd-server")))
DIFFUSION_MODEL = Path(os.getenv("ZIMAGE_DIFFUSION_MODEL", str(MODEL_ROOT / "diffusion_models" / "z_image_turbo-Q5_K_S.gguf")))
TEXT_ENCODER = Path(os.getenv("ZIMAGE_TEXT_ENCODER", str(MODEL_ROOT / "text_encoders" / "Qwen3-4B.i1-Q5_K_S.gguf")))
VAE_MODEL = Path(os.getenv("ZIMAGE_VAE_MODEL", str(MODEL_ROOT / "vae" / "ae.safetensors")))
OUTPUT_DIR = Path(os.getenv("ZIMAGE_OUTPUT_DIR", str(WORKSPACE_ROOT / "outputs")))
BACKEND_HOST = os.getenv("ZIMAGE_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("ZIMAGE_BACKEND_PORT", "1234"))
BACKEND_BASE_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
PUBLIC_PORT = int(os.getenv("ZIMAGE_PUBLIC_PORT", os.getenv("PORT", "7860")))
BOOTSTRAP_TIMEOUT = float(os.getenv("ZIMAGE_BOOTSTRAP_TIMEOUT", "1800"))
BACKEND_POLL_INTERVAL = float(os.getenv("ZIMAGE_BACKEND_POLL_INTERVAL", "1.0"))
BACKEND_REQUEST_TIMEOUT = float(os.getenv("ZIMAGE_BACKEND_REQUEST_TIMEOUT", "3600"))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Z-Image Turbo GGUF API", version="1.0.0")
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_methods=["*"],
	allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=str(OUTPUT_DIR)), name="files")

backend_ready = threading.Event()
backend_process: Optional[subprocess.Popen] = None
backend_error: Optional[str] = None
backend_bootstrap_started = False
backend_bootstrap_lock = threading.Lock()


class GenerateRequest(BaseModel):
	prompt: str = Field(..., min_length=1, max_length=8192)
	negative_prompt: str = Field(default="")
	width: int = Field(default=1024, ge=64, le=4096)
	height: int = Field(default=1024, ge=64, le=4096)
	steps: int = Field(default=20, ge=1, le=100)
	cfg_scale: float = Field(default=1.0, ge=0.0, le=20.0)
	seed: int = Field(default=-1)
	batch_size: int = Field(default=1, ge=1, le=8)
	sample_method: str = Field(default="euler")
	scheduler: str = Field(default="discrete")
	clip_skip: int = Field(default=-1)
	output_format: Literal["png", "jpeg", "webp"] = Field(default="png")
	output_compression: int = Field(default=100, ge=0, le=100)
	save_output: bool = Field(default=True)


def _validate_assets() -> None:
	missing = [
		str(path)
		for path in [SDCPP_BINARY, DIFFUSION_MODEL, TEXT_ENCODER, VAE_MODEL]
		if not path.exists()
	]
	if missing:
		raise FileNotFoundError("Missing runtime assets: " + ", ".join(missing))


def _backend_command() -> list[str]:
	return [
		str(SDCPP_BINARY),
		"--listen-ip",
		BACKEND_HOST,
		"--listen-port",
		str(BACKEND_PORT),
		"--diffusion-model",
		str(DIFFUSION_MODEL),
		"--vae",
		str(VAE_MODEL),
		"--llm",
		str(TEXT_ENCODER),
		"--diffusion-fa",
		"--offload-to-cpu",
		"--mmap",
		"--cfg-scale",
		"1.0",
		"-v",
	]


def _backend_is_alive() -> bool:
	try:
		with httpx.Client(base_url=BACKEND_BASE_URL, timeout=2.0) as client:
			response = client.get("/v1/models")
			return response.status_code == 200
	except Exception:
		return False


def _start_backend_process() -> None:
	global backend_process, backend_error

	if backend_ready.is_set() or _backend_is_alive():
		backend_ready.set()
		return

	_validate_assets()
	command = _backend_command()
	logger.info("Starting backend: %s", " ".join(command))
	backend_process = subprocess.Popen(
		command,
		cwd=str(SDCPP_DIR),
		start_new_session=True,
	)
	deadline = time.monotonic() + BOOTSTRAP_TIMEOUT
	while time.monotonic() < deadline:
		if backend_process.poll() is not None:
			backend_error = f"sd-server exited with code {backend_process.returncode}"
			logger.error(backend_error)
			return
		if _backend_is_alive():
			backend_ready.set()
			logger.info("Backend is ready")
			return
		time.sleep(BACKEND_POLL_INTERVAL)
	backend_error = f"sd-server did not become ready within {BOOTSTRAP_TIMEOUT} seconds"
	logger.error(backend_error)


def _ensure_backend_bootstrap() -> None:
	global backend_bootstrap_started
	with backend_bootstrap_lock:
		if backend_bootstrap_started:
			return
		backend_bootstrap_started = True
	thread = threading.Thread(target=_start_backend_process, daemon=True)
	thread.start()


def _wait_for_backend_ready(timeout: float = BOOTSTRAP_TIMEOUT) -> None:
	if backend_ready.is_set():
		return
	deadline = time.monotonic() + timeout
	while time.monotonic() < deadline:
		if backend_ready.is_set():
			return
		if backend_error:
			raise HTTPException(status_code=503, detail=backend_error)
		if backend_process is not None and backend_process.poll() is not None:
			raise HTTPException(
				status_code=503,
				detail=f"sd-server exited with code {backend_process.returncode}",
			)
		if _backend_is_alive():
			backend_ready.set()
			return
		time.sleep(0.5)
	raise HTTPException(status_code=503, detail="sd-server is still warming up")


def _sanitize_prompt(prompt: str) -> str:
	return prompt.replace("<sd_cpp_extra_args>", "").replace("</sd_cpp_extra_args>", "").strip()


def _build_extra_args(request: GenerateRequest) -> str:
	extra_args: dict[str, object] = {
		"width": request.width,
		"height": request.height,
		"negative_prompt": request.negative_prompt,
		"seed": request.seed,
		"batch_count": request.batch_size,
		"clip_skip": request.clip_skip,
		"sample_params": {
			"scheduler": request.scheduler,
			"sample_method": request.sample_method,
			"sample_steps": request.steps,
			"guidance": {
				"txt_cfg": request.cfg_scale,
				"img_cfg": request.cfg_scale,
			},
		},
	}
	return json.dumps(extra_args, ensure_ascii=False, separators=(",", ":"))


def _save_output_file(b64_json: str, output_format: str) -> str:
	if b64_json.startswith("data:"):
		b64_json = b64_json.split(",", 1)[1]
	raw_bytes = base64.b64decode(b64_json)
	suffix_map = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}
	suffix = suffix_map.get(output_format, ".png")
	stamp = time.strftime("%Y%m%d-%H%M%S")
	file_name = f"zimage_{stamp}_{uuid.uuid4().hex[:8]}{suffix}"
	(OUTPUT_DIR / file_name).write_bytes(raw_bytes)
	return file_name


async def _call_backend(request: GenerateRequest) -> dict[str, object]:
	prompt = _sanitize_prompt(request.prompt)
	if not prompt:
		raise HTTPException(status_code=422, detail="prompt is required")
	payload = {
		"prompt": f"{prompt} <sd_cpp_extra_args>{_build_extra_args(request)}</sd_cpp_extra_args>",
		"n": request.batch_size,
		"size": f"{request.width}x{request.height}",
		"output_format": request.output_format,
		"output_compression": request.output_compression,
	}
	async with httpx.AsyncClient(base_url=BACKEND_BASE_URL, timeout=httpx.Timeout(BACKEND_REQUEST_TIMEOUT)) as client:
		response = await client.post("/v1/images/generations", json=payload)
	if response.status_code != 200:
		detail: object = response.text
		try:
			detail = response.json()
		except Exception:
			pass
		raise HTTPException(status_code=response.status_code, detail=detail)
	return response.json()


@app.on_event("startup")
async def startup_event() -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	_ensure_backend_bootstrap()


@app.on_event("shutdown")
def shutdown_event() -> None:
	global backend_process
	if backend_process is None or backend_process.poll() is not None:
		return
	logger.info("Stopping backend ...")
	try:
		os.killpg(backend_process.pid, signal.SIGTERM)
		backend_process.wait(timeout=10)
	except Exception:
		try:
			os.killpg(backend_process.pid, signal.SIGKILL)
		except Exception:
			pass


@app.get("/")
async def root() -> dict[str, object]:
	return {
		"service": "z-image-turbo-sdcpp",
		"model": "Z-Image-Turbo-GGUF",
		"backend": "stable-diffusion.cpp sd-server",
		"generate": "/generate",
		"health": "/health",
		"ready": "/ready",
		"files": "/files",
	}


@app.get("/health")
async def health() -> dict[str, object]:
	return {
		"status": "ok",
		"backend_ready": backend_ready.is_set(),
		"backend_error": backend_error,
		"output_dir": str(OUTPUT_DIR),
	}


@app.get("/ready")
async def ready() -> dict[str, object]:
	if backend_ready.is_set():
		return {"status": "ready"}
	raise HTTPException(status_code=503, detail=backend_error or "backend is warming up")


@app.post("/generate")
async def generate(request: GenerateRequest) -> JSONResponse:
	_ensure_backend_bootstrap()
	_wait_for_backend_ready()
	backend_response = await _call_backend(request)
	images = []
	for index, item in enumerate(backend_response.get("data", [])):
		b64_json = item.get("b64_json", "") if isinstance(item, dict) else ""
		if not b64_json:
			continue
		file_name = None
		file_url = None
		if request.save_output:
			file_name = _save_output_file(b64_json, request.output_format)
			file_url = f"/files/{file_name}"
		images.append(
			{
				"index": item.get("index", index) if isinstance(item, dict) else index,
				"b64_json": b64_json,
				"file_name": file_name,
				"file_url": file_url,
			}
		)
	if not images:
		raise HTTPException(status_code=500, detail="backend returned no images")
	return JSONResponse(
		{
			"status": "success",
			"model": "Z-Image-Turbo-GGUF",
			"backend": "stable-diffusion.cpp",
			"created": backend_response.get("created"),
			"output_format": backend_response.get("output_format", request.output_format),
			"images": images,
		},
	)


if __name__ == "__main__":
	import uvicorn

	uvicorn.run("app:app", host="0.0.0.0", port=PUBLIC_PORT)
