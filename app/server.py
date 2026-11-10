"""Image generation API for one GPU: OpenAI/Together-style requests, one job at a time."""
import asyncio
import base64
import errno
import gc
import hashlib
import inspect
import io
import logging
import os
import re
import secrets
import shutil
import ssl
import sys
import threading
import time
import urllib.request
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
os.environ["HF_HOME"] = str(MODELS_DIR)  # before huggingface_hub is imported, is_downloaded relies on it

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, model_validator  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

API_KEY = os.environ.get("API_KEY", "")
LORA_DIR = Path(os.environ.get("LORA_DIR", "/loras"))
PORT = 8000

WAIT_SECONDS = 30  # a request answers within this time, with the image or with a job id to poll
MAX_QUEUE = 32
ABANDON_SECONDS = 300  # a waiting job nobody asked about for this long is skipped
RESULT_TTL_SECONDS = 600
MAX_LORA_BYTES = 1024**3
MAX_LORAS = 3

MODEL_ID = r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$"
LORA_ID = r"^[0-9a-f]{64}$"
DEVICE = "cuda"  # also the AMD device name in PyTorch's ROCm builds
OFFLOAD = ("none", "model", "sequential")

log = logging.getLogger("inference")
app = FastAPI(title="Image inference server", docs_url=None, redoc_url=None, openapi_url=None)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: Optional[dict] = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers

    def response(self) -> JSONResponse:
        body = {"error": {"message": self.message, "type": "api_error", "code": self.code}}
        return JSONResponse(body, status_code=self.status, headers=self.headers)


@app.exception_handler(ApiError)
async def _api_error(_request, exc: ApiError):
    return exc.response()


@app.exception_handler(StarletteHTTPException)
async def _http_error(_request, exc: StarletteHTTPException):
    return ApiError(exc.status_code, "not_found" if exc.status_code == 404 else "invalid_request",
                    str(exc.detail)).response()


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError):
    # Only location and message: the raw input may contain a student's prompt.
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"] if part != "body")
    return ApiError(400, "invalid_request", f"{where}: {first['msg']}".strip(": ")).response()


@app.middleware("http")
async def _require_api_key(request: Request, call_next):
    if request.url.path != "/health":
        supplied = request.headers.get("authorization", "").encode()
        # An empty API_KEY rejects everything, also when started without main().
        if not API_KEY or not secrets.compare_digest(supplied, f"Bearer {API_KEY}".encode()):
            return ApiError(401, "invalid_api_key", "Missing or wrong API key.").response()
    return await call_next(request)


class Lora(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(pattern=LORA_ID)
    scale: float = Field(1.0, ge=0, le=4)


class GenerateRequest(BaseModel):
    # Unknown fields are errors: a typo must not quietly produce an image without the LoRA.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str = Field(pattern=MODEL_ID)
    prompt: str = Field(min_length=1, max_length=4000)
    n: int = Field(1, ge=1, le=4)
    width: Optional[int] = Field(None, ge=64, le=2048, multiple_of=8)
    height: Optional[int] = Field(None, ge=64, le=2048, multiple_of=8)
    steps: Optional[int] = Field(None, ge=1, le=100)
    seed: Optional[int] = Field(None, ge=0, le=2**63 - 1)
    guidance_scale: Optional[float] = Field(None, ge=0, le=50)
    negative_prompt: Optional[str] = Field(None, max_length=4000)
    response_format: Optional[Literal["b64_json"]] = None
    image_loras: list[Lora] = Field(default_factory=list, max_length=MAX_LORAS)

    @model_validator(mode="before")
    @classmethod
    def _split_size(cls, data):
        if not isinstance(data, dict) or data.get("size") is None:
            return {k: v for k, v in data.items() if k != "size"} if isinstance(data, dict) else data
        data = dict(data)
        match = re.fullmatch(r"(\d{1,5})x(\d{1,5})", str(data.pop("size")))
        if not match:
            raise ValueError("size must look like 1024x1024")
        if data.get("width") is not None or data.get("height") is not None:
            raise ValueError("use size or width and height, not both")
        data["width"], data["height"] = int(match[1]), int(match[2])
        return data


# --- GPU and Hugging Face. torch and diffusers load late so the API can be tested without a GPU. ---

def load_pipeline(model: str, local_only: bool):
    import torch
    from diffusers import DiffusionPipeline

    # safetensors only and no remote code: a Hugging Face repo can't run code on the node.
    return DiffusionPipeline.from_pretrained(
        model, dtype=torch.bfloat16, use_safetensors=True, trust_remote_code=False,
        local_files_only=local_only,
    )


def place_on_gpu(pipe, level: int) -> None:
    import torch

    step = OFFLOAD[level]
    modules = {name: part for name, part in pipe.components.items() if isinstance(part, torch.nn.Module)}
    if step == "none":
        # On Windows loading "succeeds" in shared memory and only fails minutes later while generating.
        needed = sum(p.numel() * p.element_size() for part in modules.values() for p in part.parameters())
        free, _ = torch.cuda.mem_get_info()
        if needed > free:
            raise RuntimeError(f"out of memory: the model needs {needed // 2**20} MB, {free // 2**20} MB is free")
        pipe.to(DEVICE)
    elif step == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
        if hasattr(getattr(pipe, "vae", None), "enable_tiling"):
            pipe.vae.enable_tiling()


def free_gpu_memory() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def read_lora(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(path)


def make_generator(seed: int):
    import torch

    return torch.Generator("cpu").manual_seed(seed)


def check_repo(model: str) -> None:
    """Fail fast, before a long download, on repos this server can't load."""
    from huggingface_hub import HfApi

    files = {sibling.rfilename for sibling in HfApi().model_info(model).siblings}
    if "model_index.json" not in files or not any(f.endswith(".safetensors") for f in files):
        raise ApiError(400, "model_unsupported",
                       f"{model} is not a diffusers model with safetensors weights.")


def cached_models() -> dict[str, int]:
    from huggingface_hub import CacheNotFound, scan_cache_dir

    try:
        return {repo.repo_id: repo.size_on_disk for repo in scan_cache_dir().repos}
    except CacheNotFound:
        return {}


def gpu_info() -> dict:
    import torch

    try:
        free, total = torch.cuda.mem_get_info()
        return {"name": torch.cuda.get_device_name(0), "vram_total_mb": total // 2**20,
                "vram_used_mb": (total - free) // 2**20}
    except Exception:  # memory info can be missing on some drivers, status must still answer
        return {"name": None, "vram_total_mb": None, "vram_used_mb": None}


def free_lora_space() -> int:
    return shutil.disk_usage(LORA_DIR).free


# --- Which models are fully downloaded. The HF cache also lists half-finished downloads. ---

def _marker(model: str) -> Path:
    return MODELS_DIR / "ready" / model.replace("/", "--")


def is_downloaded(model: str) -> bool:
    return _marker(model).exists() and (MODELS_DIR / "hub" / f"models--{model.replace('/', '--')}").exists()


def mark_downloaded(model: str) -> None:
    _marker(model).parent.mkdir(parents=True, exist_ok=True)
    _marker(model).touch()


# --- Errors ---

def _chain(exc: Optional[BaseException]):
    while exc is not None:
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_oom(exc: BaseException) -> bool:
    # ROCm builds may report it as a plain RuntimeError ("HIP out of memory").
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def to_api_error(exc: BaseException, status: int = 500, code: str = "generation_failed") -> ApiError:
    if isinstance(exc, ApiError):
        return exc
    for link in _chain(exc):
        name = type(link).__name__
        if name == "GatedRepoError":
            return ApiError(403, "model_gated", "This model needs access rights: set HF_TOKEN.")
        if name == "RepositoryNotFoundError":
            return ApiError(404, "model_not_found", "This model does not exist on Hugging Face.")
        if isinstance(link, OSError) and link.errno == errno.ENOSPC:
            return ApiError(507, "disk_full", "The disk of this node is full.")
        if is_oom(link):
            return ApiError(503, "gpu_out_of_memory", "This job does not fit on this GPU.")
    return ApiError(status, code, f"Job failed ({type(exc).__name__}), see the server log.")


# --- The model on the GPU ---

class Engine:
    """Only ever touched from the single worker thread, so it needs no locks."""

    def __init__(self):
        self.pipe = None
        self.model = None
        self.level = None
        # (model, level) -> smallest job that ran out of memory there. By size, so a big image
        # doesn't slow later small ones, and an image of the same or larger size skips the level.
        self.too_big: dict[tuple, int] = {}

    def unload(self) -> None:
        self.pipe = self.model = self.level = None
        free_gpu_memory()

    def _ensure_loaded(self, job, model: str, level: int) -> None:
        if self.pipe is not None and self.model == model and self.level == level:
            return
        downloaded = is_downloaded(model)
        job.status = "loading" if downloaded else "downloading"
        self.unload()
        self.model, self.level = model, level
        try:
            if not downloaded:
                # A leftover marker would make a new, half-finished download look complete.
                _marker(model).unlink(missing_ok=True)
                check_repo(model)
            # Once complete it never needs Hugging Face again, also when that is down.
            try:
                pipe = load_pipeline(model, local_only=downloaded)
            except Exception as exc:
                if not downloaded or is_oom(exc):
                    raise
                # The cache was damaged, e.g. cleaned up by hand: fetch the missing files once.
                log.warning("cached copy of %s does not load, downloading it again", model)
                _marker(model).unlink(missing_ok=True)
                downloaded = False
                job.status = "downloading"
                check_repo(model)
                pipe = load_pipeline(model, local_only=False)
            mark_downloaded(model)
            job.status = "loading"
            place_on_gpu(pipe, level)
        except Exception as exc:
            self.model = self.level = None
            if is_oom(exc):
                raise
            code = "model_load_failed" if downloaded else "model_download_failed"
            error = to_api_error(exc, 502, code)
            if error.code == code:  # expected errors like a wrong model name need no traceback
                log.exception("could not load %s", model)
            raise error from exc
        self.pipe = pipe

    def _attach_loras(self, loras: list[Lora]) -> None:
        pipe = self.pipe
        if not hasattr(pipe, "load_lora_weights"):
            raise ApiError(422, "lora_incompatible", f"{self.model} does not support LoRAs.")
        names = []
        for index, lora in enumerate(loras):
            path = LORA_DIR / lora.path
            try:
                state_dict = read_lora(path)
                os.utime(path)  # newest is evicted last
            except FileNotFoundError:
                raise ApiError(404, "lora_not_found", f"Upload LoRA {lora.path} again.") from None
            name = f"lora{index}"
            try:
                pipe.load_lora_weights(state_dict, adapter_name=name)
            except Exception as exc:
                if is_oom(exc):
                    raise
                raise ApiError(422, "lora_incompatible",
                               f"LoRA {lora.path} does not fit {self.model}.") from exc
            # diffusers can skip a LoRA with only a warning when no layer matches.
            if name not in {a for adapters in pipe.get_list_adapters().values() for a in adapters}:
                raise ApiError(422, "lora_incompatible",
                               f"LoRA {lora.path} does not fit {self.model}.")
            names.append(name)
        pipe.set_adapters(names, adapter_weights=[lora.scale for lora in loras])

    def _detach_loras(self) -> None:
        try:
            self.pipe.unload_lora_weights()
        except Exception:
            # Never risk one student's LoRA ending up in the next image: drop the whole model.
            log.exception("could not remove LoRA, unloading the model")
            self.unload()

    def _run(self, job, req: GenerateRequest) -> list:
        pipe = self.pipe
        params = inspect.signature(pipe.__call__).parameters
        if "prompt" not in params:
            raise ApiError(400, "model_unsupported", f"{req.model} is not a text-to-image model.")
        # Only what the caller set, so each model keeps its own defaults.
        names = {"n": "num_images_per_prompt", "width": "width", "height": "height",
                 "steps": "num_inference_steps", "guidance_scale": "guidance_scale",
                 "negative_prompt": "negative_prompt", "seed": "generator"}
        kwargs = {"prompt": req.prompt}
        for field, param in names.items():
            value = getattr(req, field)
            if field not in req.model_fields_set or value is None:
                continue
            if param not in params:
                raise ApiError(400, "unsupported_param", f"{req.model} does not accept '{field}'.")
            kwargs[param] = make_generator(value) if field == "seed" else value
        job.status = "generating"
        try:
            if req.image_loras:
                self._attach_loras(req.image_loras)
            return pipe(**kwargs).images
        finally:
            if req.image_loras:
                self._detach_loras()

    def generate(self, job, req: GenerateRequest) -> dict:
        work = (req.width or 1024) * (req.height or 1024) * req.n
        levels = [level for level in range(len(OFFLOAD))
                  if work < self.too_big.get((req.model, level), float("inf"))]
        # Memory may be free again by now, so the last level is always worth a try.
        for level in levels or [len(OFFLOAD) - 1]:
            placed = False
            try:
                self._ensure_loaded(job, req.model, level)
                placed = True
                images = self._run(job, req)
                return _image_response(job, req, images)
            except Exception as exc:
                if not is_oom(exc):
                    raise
                log.warning("out of GPU memory while %s on offload level %s",
                            "generating" if placed else "loading", OFFLOAD[level])
                # Not even loading works: that doesn't depend on the image size.
                self.too_big[req.model, level] = min(work if placed else 0,
                                                     self.too_big.get((req.model, level), work))
            # Outside the except block: its traceback keeps the GPU tensors alive.
            self.unload()
        raise ApiError(503, "gpu_out_of_memory", f"{req.model} does not fit on this GPU.")


def _image_response(job, req: GenerateRequest, images: list) -> dict:
    data = []
    for index, image in enumerate(images):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        data.append({"index": index, "b64_json": base64.b64encode(buffer.getvalue()).decode()})
    return {"id": job.id, "created": int(time.time()), "model": req.model, "object": "list", "data": data}


engine = Engine()


# --- Queue: one worker thread, first in first out, never two jobs on the GPU. ---

class Job:
    def __init__(self, model: Optional[str]):
        self.id = uuid.uuid4().hex
        self.model = model
        self.status = "queued"
        self.result = None
        self.error: Optional[ApiError] = None
        self.future = None
        self.last_seen = time.monotonic()
        self.done_at: Optional[float] = None


executor = ThreadPoolExecutor(max_workers=1)
lock = threading.Lock()
jobs: dict[str, Job] = {}
pending: deque[Job] = deque()
running: Optional[Job] = None


def _run_job(job: Job, work) -> None:
    global running
    with lock:
        pending.remove(job)
        running = job
    try:
        if time.monotonic() - job.last_seen > ABANDON_SECONDS:
            job.error = ApiError(404, "job_not_found", "Nobody asked for this job anymore.")
        else:
            job.result = work(job)
    except ApiError as exc:
        job.error = exc
    except Exception as exc:
        log.exception("job %s failed", job.id)
        job.error = to_api_error(exc)
    finally:
        job.done_at = time.monotonic()
        with lock:
            running = None


def _submit(model: Optional[str], work) -> Job:
    now = time.monotonic()
    for job_id in [i for i, j in jobs.items() if j.done_at and now - j.done_at > RESULT_TTL_SECONDS]:
        del jobs[job_id]
    with lock:
        if len(pending) >= MAX_QUEUE:
            raise ApiError(503, "queue_full", "The queue of this node is full.", {"Retry-After": "30"})
        job = Job(model)
        jobs[job.id] = job
        pending.append(job)
    job.future = executor.submit(_run_job, job, work)
    return job


def _job_response(job: Job) -> JSONResponse:
    if job.done_at is None:
        with lock:
            position = pending.index(job) + 1 if job in pending else 0
        return JSONResponse({"id": job.id, "status": job.status, "queue_position": position, "data": []},
                            status_code=202, headers={"Retry-After": "2"})
    if job.error is not None:
        raise job.error
    return JSONResponse(job.result)


async def _wait_and_respond(job: Job) -> JSONResponse:
    await asyncio.wait({asyncio.wrap_future(job.future)}, timeout=WAIT_SECONDS)
    return _job_response(job)


# --- Routes ---

@app.post("/v1/images/generations")
async def generate(req: GenerateRequest):
    for lora in req.image_loras:
        if not (LORA_DIR / lora.path).exists():
            raise ApiError(404, "lora_not_found", f"Upload LoRA {lora.path} again.")
    return await _wait_and_respond(_submit(req.model, lambda job: engine.generate(job, req)))


@app.get("/v1/images/generations/{job_id}")
async def job_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise ApiError(404, "job_not_found", "Unknown or expired job: send the request again.")
    job.last_seen = time.monotonic()
    return _job_response(job)


@app.post("/v1/unload")
async def unload():
    def work(job):
        job.status = "unloading"
        engine.unload()
        engine.too_big.clear()  # memory errors during training say nothing about the model
        return {"id": job.id, "object": "unload", "status": "unloaded"}

    return await _wait_and_respond(_submit(None, work))


def _lora_files() -> list[Path]:
    return [p for p in LORA_DIR.iterdir() if re.fullmatch(LORA_ID, p.name)]


def _room_for(needed: int) -> bool:
    oldest_first = sorted(_lora_files(), key=lambda p: p.stat().st_mtime)
    # Never remove other students' LoRAs for a file that won't fit anyway.
    if free_lora_space() + sum(p.stat().st_size for p in oldest_first) < needed:
        return False
    while free_lora_space() < needed and oldest_first:
        oldest_first.pop(0).unlink(missing_ok=True)
    return True


async def _refuse_upload(request: Request, error: ApiError) -> ApiError:
    # Answering before the body is read looks like a network error to most HTTP clients.
    async for _ in request.stream():
        pass
    return error


@app.post("/v1/loras")
async def upload_lora(request: Request):
    # Raw body on purpose: FastAPI's UploadFile would write large files to disk.
    length = request.headers.get("content-length", "")
    if not length.isdigit():
        raise ApiError(411, "length_required", "Send a Content-Length header.")
    length = int(length)
    if length > MAX_LORA_BYTES:
        raise await _refuse_upload(request, ApiError(413, "lora_too_large", f"A LoRA can be at most {MAX_LORA_BYTES} bytes."))
    if not _room_for(length):
        raise await _refuse_upload(request, ApiError(507, "disk_full", "This LoRA does not fit in the memory of this node."))
    temp = LORA_DIR / f".{uuid.uuid4().hex}.tmp"
    digest, received = hashlib.sha256(), 0
    try:
        with temp.open("wb") as file:
            async for chunk in request.stream():
                received += len(chunk)
                if received > length:
                    break
                digest.update(chunk)
                file.write(chunk)
        if received != length:
            raise ApiError(400, "invalid_lora", "The upload does not match its Content-Length.")
        _validate_safetensors(temp)
        lora_id = digest.hexdigest()
        temp.replace(LORA_DIR / lora_id)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise ApiError(507, "disk_full", "This LoRA does not fit in the memory of this node.") from exc
        raise
    finally:
        temp.unlink(missing_ok=True)
    return {"id": lora_id, "object": "lora", "bytes": length}


def _validate_safetensors(path: Path) -> None:
    from safetensors import safe_open

    try:
        with safe_open(path, framework="np") as file:
            empty = not list(file.keys())
    except Exception as exc:
        raise ApiError(422, "invalid_lora", "This is not a valid safetensors file.") from exc
    if empty:
        raise ApiError(422, "invalid_lora", "This safetensors file is empty.")


@app.delete("/v1/loras/{lora_id}")
async def delete_lora(lora_id: str):
    if not re.fullmatch(LORA_ID, lora_id):
        raise ApiError(400, "invalid_request", "A LoRA id is 64 hexadecimal characters.")
    path = LORA_DIR / lora_id
    existed = path.exists()
    path.unlink(missing_ok=True)
    return {"id": lora_id, "object": "lora", "deleted": existed}


@app.get("/v1/models")
def list_models():  # sync: walks the disk, FastAPI runs it in a thread
    sizes = cached_models()
    data = [{"id": model, "object": "model", "size_mb": size // 2**20,
             "loaded": engine.model == model and engine.pipe is not None}
            for model, size in sorted(sizes.items()) if is_downloaded(model)]
    return {"object": "list", "data": data}


@app.get("/v1/status")
def status():
    with lock:
        current, queue = running, [job.model for job in pending]
    level = engine.level
    return {"state": current.status if current else "idle", "loaded_model": engine.model,
            "offload": OFFLOAD[level] if level is not None else None, "queue": queue,
            "loras": sorted(p.name for p in _lora_files()), "gpu": gpu_info()}


@app.get("/health")
async def health():
    return {"status": "ok"}


# --- Start ---

def is_tmpfs(path: Path, mounts: str) -> bool:
    best, best_type = "", ""
    target = str(path)
    for line in mounts.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = fields[1].replace("\\040", " ")
        inside = target == mount or target.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) >= len(best):
            best, best_type = mount, fields[2]
    return best_type == "tmpfs"


def _startup_problems() -> list[str]:
    problems = []
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    if not API_KEY:
        problems.append("API_KEY is not set.")
    if not (os.environ.get("TLS_CERT") and os.environ.get("TLS_KEY")) and os.environ.get("ALLOW_HTTP") != "1":
        problems.append("Set TLS_CERT and TLS_KEY, or ALLOW_HTTP=1 behind a TLS proxy or for local testing: "
                        "without TLS the LoRAs and the API key cross the network unencrypted.")
    if not is_tmpfs(LORA_DIR.resolve(), Path("/proc/mounts").read_text()):
        problems.append(f"LORA_DIR ({LORA_DIR}) must be a tmpfs, so LoRAs never reach the disk.")
    import torch

    if not torch.cuda.is_available():
        problems.append("PyTorch sees no GPU. Check the driver and the docker compose profile.")
    return problems


def _healthcheck() -> int:
    tls = bool(os.environ.get("TLS_CERT"))
    context = ssl._create_unverified_context() if tls else None  # localhost, certificate is not the point
    url = f"{'https' if tls else 'http'}://127.0.0.1:{PORT}/health"
    try:
        with urllib.request.urlopen(url, timeout=5, context=context) as response:
            return 0 if response.status == 200 else 1
    except OSError:
        return 1


def main() -> None:
    if "--health" in sys.argv:
        sys.exit(_healthcheck())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    problems = _startup_problems()
    if problems:
        sys.exit("Not starting:\n- " + "\n- ".join(problems))
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT, ssl_certfile=os.environ.get("TLS_CERT") or None,
                ssl_keyfile=os.environ.get("TLS_KEY") or None)


if __name__ == "__main__":
    main()
