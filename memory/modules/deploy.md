# Deploy and tests

## Where things live
- Layout: `app/` = server + image requirements, `tests/` = all tests + e2e script, root = Docker/docs
- `Dockerfile` — build args `BASE_IMAGE`, `TORCH_INDEX`, `TORCH_VERSION`, `ROCDXG_VERSION`; no models in the image
- Two compose files, both pull from Docker Hub (no `build:`), picked per machine with `COMPOSE_FILE` in `.env`:
  - `compose.nvidia.yaml` — `inference` + `ollama` + `ai-toolkit`, no profiles. ai-toolkit is CUDA-only
    (driver >= 580), `AI_TOOLKIT_AUTH` required.
  - `compose.amd.yaml` — profile `linux` (`inference` + `ollama` rocm) or `wsl` (`inference-wsl` + `rocdxg`
    one-shot + `ollama-wsl`; the user wants everything in Docker, no Windows app). `rocdxg` copies librocdxg from
    our image into a volume; Ollama's bundled ROCm 7.2 loads it via `LD_LIBRARY_PATH` (tested 2026-11-30, 100% GPU).
    One `:amd` image for both: librocdxg only acts with `HSA_ENABLE_DXG_DETECTION=1`.
    Native Linux with librocdxg inside is untested.
- Images `jsimons/image-infrence-server:nvidia` / `:amd` (spelling as the user chose it), built and pushed by
  `push-nvidia.bat` / `push-amd.bat` (AMD build args live there now). `.bat` files are CRLF (`.gitattributes`).
- All ports (inference too) bound to `STACK_BIND` (default 127.0.0.1); SSL is done by a proxy, see decisions.md. Extra GPU: name the service (`up -d inference`)
  or Ollama/ai-toolkit start twice. Volume `inference-models` has a fixed name, shared by both files.
- ai-toolkit's sqlite DB (`/app/ai-toolkit/aitk_db.db`, single file, tables made at build) is not persisted on
  purpose. Separate HF cache volume: sharing `inference-models` mixes root (ai-toolkit) and uid 1000 owners.
- `app/requirements.txt` — pinned, no torch; `tests/requirements.txt` — pytest, httpx
- `tests/conftest.py` — adds `app/` to `sys.path`, points `MODELS_DIR`/`LORA_DIR` to a temp folder before `server` is imported
- `tests/test_server.py` — fake pipeline, no GPU/torch/internet; `tests/test_integration.py` — real diffusers, tiny
  HF models on the CPU, needs internet

## Versions
- NVIDIA: torch 2.14.1 + torchvision 0.29.1 + cu126 (cu126 for older drivers). torchvision is needed by Qwen-Image. 2.15.0 only exists for cu132.
- AMD: `rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0`, AMD's production pairing for
  WSL (Adrenalin 26.2.2 + ROCm 7.2.1). Tests pass on torch 2.10 and 2.15 CPU.

## Tested on a real GPU (2026-11-05)
- RX 7800 XT, Windows 10, Docker Desktop, profile `amd-wsl`: works. librocdxg 1.2.2 is baked in.
- SD 1.5 512x512, 20 steps: about 4 s. First image per new size: 1-3 min (kernel build, cached in
  `/models/amd-cache`). FLUX.2 klein 4B doesn't fit 16 GB: about 110 s per image (WSL copies 0.13 GB/s).
- Image is 46 GB. `tests/e2e_check.py` checks all endpoints against a running node.

## Test the image without a GPU
`docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t inference-server:test .`,
then run with `python3 -c` that replaces `server.place_on_gpu` by a no-op and calls `uvicorn.run`.

_Last updated: 2026-11-05, after testing on the AMD GPU. NVIDIA profile still untested._
