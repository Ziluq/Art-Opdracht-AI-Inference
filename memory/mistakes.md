# Known Pitfalls

- **2026-11-05** — `torch_dtype` is deprecated in diffusers 0.42: use `dtype`.
- **2026-11-05** — The HF cache lists half-finished downloads, so `scan_cache_dir` alone can't say what is
  complete. Use `is_downloaded`. Remove a stale marker before downloading again, or a half download looks done.
- **2026-11-05** — A `model_download_failed` was not logged at first although the message pointed to the log.
  Every error turned into an ApiError on the load path must call `log.exception` first.
- **2026-11-05** — `HF_HOME` was only set inside server.py, so `hf cache ls` in the container looked in the
  wrong folder. It is now also set in the Dockerfile.
- **2026-11-05** — On Windows, very long paths break HF downloads (MAX_PATH): use a short `MODELS_DIR` when
  testing outside Docker. In Git Bash, set `MSYS_NO_PATHCONV=1` for openssl `-subj` and docker paths.
- **2026-11-05** — The test fixture replaces `server.executor`, so it can't prove the real pool has one worker.
  `test_the_real_worker_pool_runs_one_job_at_a_time` covers that separately.
- **2026-11-05** — On AMD, PyTorch's ROCm build uses plain (math) attention unless
  `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, asking 8-16 GB per image: real OOM on small models.
- **2026-11-05** — On Windows/WSL a model larger than VRAM still "loads" (driver spills to system memory)
  and fails only while generating. Don't rely on `.to("cuda")` failing; check size vs `mem_get_info`.
- **2026-11-05** — Remembering the offload level per image shape reloaded the model for every new size.
  Remember the smallest job size that failed per (model, level) instead.
- **2026-11-05** — Testing crashes: PID 1 in a container ignores signals sent from inside, and `docker kill`
  counts as a manual stop. Kill the host PID with `docker run --privileged --pid=host`.
- **2026-11-05** — A LoRA "changing the image" is not proof it works: check the images. The pixel-art LoRA
  needed its trigger word plus "pixel art" in the prompt.
- **2026-11-05** — On Windows an empty env var is removed, so `.env` wins over `VAR=`; use `--env-file`.
- **2026-11-05** — The first `__call__` positional argument of Flux2KleinPipeline is `image`: always pass
  `prompt=` by name.
- **2026-11-05** — A test that imports diffusers before `server.py` freezes huggingface_hub's cache path at
  the default. `tests/conftest.py` must set `HF_HOME` itself.
- **2026-11-05** — A completion marker can outlive a damaged HF cache. `_ensure_loaded` downloads again once
  when a marked model fails to load from the cache.
- **2026-11-10** — Qwen-Image needs `torchvision` (Qwen3VL processor). The NVIDIA image only had torch: 502 after
  the full download. Pin torchvision next to torch in the Dockerfile.
- **2026-11-30** — `docker cp` of `/opt/rocm/lib/librocdxg.so.1` (a symlink) failed with a doubled path; copy the
  real file `librocdxg.so.1.2.2`. Without librocdxg, Ollama's ROCm build segfaults in `--list-devices` under WSL
  and falls back to the CPU.
- **2026-11-30** — Docker Desktop's `com.docker.backend` (image unpacking) runs on Windows, outside the
  `.wslconfig` `processors=` limit: a 46 GB pull can still take the whole CPU.
- **2026-12-11** — Writing a file through the Bash tool (heredoc, python, sed) can join a trailing `\` and the
  newline into spaces: README shell commands lost their line breaks that way. Use the Edit tool for lines
  ending in `\`, and check with `grep ... | cat -A`.
