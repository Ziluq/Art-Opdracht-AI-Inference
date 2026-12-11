# Changelog
Newest version at the top. One version per shipped change, numbered V1, V2, V3, ...

## V9 - 2026-12-11
- README review, checked against `app/server.py`, both compose files and the running WSL stack:
  - "Hele stack" table: Ollama on AMD Windows is "ja" (stale since V8, `ollama-wsl`).
  - "Een eerste beeld" curl and the "AMD op Windows" torch check had lost their `\` line breaks (three
    spaces instead); restored.
  - "Backend op dezelfde machine": `PORT=8001` in `.env` plus `docker compose up -d`, no `-f`/`--profile`.
  - "Starten": `AI_TOOLKIT_AUTH` only for NVIDIA; "Meerdere GPU's" only for NVIDIA and AMD Linux
    (`inference-wsl` has no `GPU_ID`); `hf cache` note for `inference-wsl`; clearer SD 1.5 timing.
  - "Mappen": added `ai-toolkit/` and `CHANGELOG.md`.
- `.env.example`: `COMPOSE_PROFILES=wsl` comment said "run Ollama as the Windows app"; now server + Ollama.
- Check: every `](#...)` link matches a heading; the README curl and torch commands ran as written on the
  WSL stack (200 with a PNG, `True AMD Radeon RX 7800 XT`); `docker compose --env-file <PORT=8001> config`
  publishes 8001.

## V8 - 2026-11-30
- Ollama in Docker on AMD via WSL (was: Windows app). `compose.amd.yaml` profile `wsl`: new one-shot service
  `rocdxg` copies `librocdxg.so.1.2.2` from `jsimons/image-infrence-server:amd` into volume `rocdxg`; new service
  `ollama-wsl` (`ollama/ollama:0.40.16-rocm`, `/dev/dxg`, `/usr/lib/wsl`, `HSA_ENABLE_DXG_DETECTION=1`,
  `LD_LIBRARY_PATH` with `/opt/rocdxg`). Ollama bundles ROCm 7.2 like our image, so the same librocdxg fits.
  README "Hele stack" and "AMD op Windows" updated (port 8001 when the backend runs on the same machine).
- Check: `docker compose -f compose.amd.yaml --profile wsl logs ollama-wsl | grep "inference compute"` shows
  `library=ROCm ... AMD Radeon RX 7800 XT`; `ollama ps` shows `100% GPU` for qwen3-vl:2b.

## V7 - 2026-11-10
- SSL is done by a proxy or tunnel in front of the node. The compose files run the server on plain HTTP
  (`ALLOW_HTTP=1`), mount no certificates and bind every port, the inference server too, to `STACK_BIND`
  (default 127.0.0.1). README section "TLS" became "SSL via een proxy"; examples no longer pass a cert.
- `.env.example` explains every setting and the ports.

## V6 - 2026-11-10
- The whole stack per GPU brand: `compose.nvidia.yaml` (inference server, Ollama, ai-toolkit for LoRA
  training) and `compose.amd.yaml` (inference server, plus Ollama on Linux; profiles `linux` and `wsl`).
  `compose.yaml` is gone; pick the file with `COMPOSE_FILE` in `.env`.
- Images on Docker Hub: `jsimons/image-infrence-server:nvidia` and `:amd`, built and pushed by
  `push-nvidia.bat` and `push-amd.bat`. One AMD image for Linux and WSL (librocdxg only acts with
  `HSA_ENABLE_DXG_DETECTION=1`).
- Ollama and ai-toolkit listen on 127.0.0.1 unless `STACK_BIND` says otherwise; `AI_TOOLKIT_AUTH` is required.
- The server service is now `inference` (`inference-wsl` on AMD/Windows). Extra GPUs: `up -d inference`.

## V5 - 2026-11-06
- `docs/API.md` merged back into the README, so there is one file. The API reference is now the
  section "API"; `docs/` is gone.
- New README section "LoRA's": how the server handles LoRAs (tmpfs, eviction, detach after each job,
  `lora_incompatible` only catches a different architecture, no owners) and what the backend must do
  (one base model, training with `/v1/unload`, storage as `<sha256>.safetensors` plus a table, upload on
  `lora_not_found`, delete on every node).

## V4 - 2026-11-05
- New `docs/API.md`: every endpoint with fields, limits, responses, the 200/202 polling flow, node
  choice with `/v1/status`, and all error codes. Written from `app/server.py`.
- README: the API parts (making images, LoRA, node choice, training/unload, error table) moved to
  `docs/API.md`, so they live in one place. README keeps a short example and a link.

## V3 - 2026-11-05
- Folder structure: `server.py` and `requirements.txt` moved to `app/`; tests, `conftest.py` and
  `e2e_check.py` moved to `tests/`; `requirements-dev.txt` became `tests/requirements.txt`. The root keeps
  only Docker files, docs and config. Inside the image nothing changed (`/app/server.py`).
- Updated: `Dockerfile` COPY paths, `.dockerignore`, `tests/conftest.py` (adds `app/` to `sys.path`),
  README (new "Mappen" table and test commands).
- `Engine._ensure_loaded`: when a model marked as downloaded no longer loads from the cache (damaged or
  partly cleaned up), it is downloaded again once instead of failing with `model_load_failed` forever.
- `tests/conftest.py` also sets `HF_HOME`: the integration tests imported diffusers before `server.py`
  set it, so they read the wrong cache.
- Check: `pytest tests` from the repo root (94 passed). Docker image not rebuilt: Docker Desktop was reset.

## V2 - 2026-11-05
- Tested every endpoint on a real GPU (RX 7800 XT, Docker Desktop on Windows 10, profile `amd-wsl`)
  with FLUX.2 klein 4B, SD 1.5 and real ai-toolkit LoRAs. New `e2e_check.py` repeats that test on any
  node and saves the images.
- `amd-wsl` profile: librocdxg is now inside the image (`ROCDXG_VERSION` build arg) and only
  `/usr/lib/wsl` is mounted, so the host needs no ROCm. Works on Windows 10.
- AMD profiles set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`: without it attention asked for 8-16 GB
  per image and ran out of memory. MIOpen/comgr kernel caches moved to `/models/amd-cache`, so a new
  image size costs 1-3 minutes only once, not after every restart.
- `Engine.generate`: the offload level is now remembered per model by job size (`too_big`), so a new
  image size no longer reloads the model. On Windows loading "succeeds" and only generating fails.
- `place_on_gpu`: skips the `none` level when the model is larger than free VRAM, instead of loading
  it for minutes first.
- `upload_lora`: a LoRA that can never fit no longer evicts all other LoRAs first (`_room_for`), and
  413/507 are sent after reading the body, so clients see the error instead of a broken connection.
- Expected load errors (wrong model name, no safetensors) no longer log a traceback.
- 404/405 for unknown routes use the OpenAI error shape. Compose adds `no-new-privileges`.
- Check: `pytest test_server.py test_integration.py` (93 passed) and
  `python e2e_check.py --key $API_KEY --cert certs/cert.pem --lora <lora>`.

## V1 - 2026-11-05
- New image generation server in `server.py` (FastAPI): OpenAI/Together-style
  `POST /v1/images/generations`, with `GET /v1/images/generations/{id}`, `POST`/`DELETE /v1/loras`,
  `GET /v1/models`, `GET /v1/status`, `POST /v1/unload` and `GET /health`.
- Requests answer within `WAIT_SECONDS` (30 s): `200` with the image or `202` with a job id to poll,
  so no client or proxy timeouts. One `ThreadPoolExecutor` worker keeps jobs in order on the GPU.
- `model` is any Hugging Face diffusers repo, downloaded on first use, safetensors only and no remote
  code. A marker in `/models/ready/` separates complete downloads from half ones in the HF cache.
- LoRAs are pushed to the node and live in a tmpfs (`/loras`), addressed by SHA-256. No URL fetching,
  so no SSRF and no way to intercept a link. Always detached after a job in `Engine._run`.
- `Engine.generate` retries on out of memory: none, then model offload, then sequential offload. It
  remembers the level per model and image shape, so 16 GB nodes need no settings.
- `Dockerfile` and `compose.yaml` with profiles `nvidia`, `amd` and `amd-wsl`: same code, `torch.cuda`
  also works on ROCm builds.
- Check: `pytest test_server.py test_integration.py`. Not yet run on a real GPU, see README "Tests".
