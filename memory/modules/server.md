# Server (app/server.py)

## Where things live
- `GenerateRequest`, `Lora` — request validation, `extra="forbid"`, `size` split into width/height
- `load_pipeline`, `place_on_gpu`, `free_gpu_memory`, `read_lora`, `make_generator`, `check_repo`,
  `cached_models`, `gpu_info`, `free_lora_space` — all torch/HF contact, swapped out in tests
- `_marker`, `is_downloaded`, `mark_downloaded` — complete-download marker in `/models/ready/`
- `to_api_error`, `is_oom` — follow the exception chain, diffusers wraps HF errors in OSError
- `Engine` — model on the GPU: `_ensure_loaded`, `_attach_loras`, `_detach_loras`, `_run`, `generate`
- `Job`, `_run_job`, `_submit`, `_job_response`, `_wait_and_respond` — queue and 200/202 answers
- Routes at the bottom, then `_startup_problems` and `main` (refuses to start when unsafe)

## How it fits together
Route validates -> `_submit` queues on a 1-worker executor -> `_wait_and_respond` waits up to
`WAIT_SECONDS`, then answers 200 or 202. The job keeps running; GET by id reads the same Job.
`Engine` is only touched from the worker thread. `jobs` only from the event loop. `pending` and
`running` are shared and guarded by `lock`.

## Notes / gotchas
- The OOM retry must call `self.unload()` outside the `except` block: the traceback keeps tensors alive.
- `_detach_loras` drops the whole model if removing a LoRA fails, so a LoRA can't reach the next student.
- `too_big[(model, level)]` = smallest job size that ran out of memory; same or larger jobs skip that level.
- `place_on_gpu` refuses level `none` when model bytes > free VRAM (Windows would 'load' it anyway).
- Upload uses the raw body because FastAPI `UploadFile` spools large files to disk.
- `_room_for` never evicts LoRAs for an upload that can't fit; `_refuse_upload` reads the body before 413/507.
- Auth is middleware, so it runs before any body is read.
- Validation errors return location and message only, never the input (prompts stay private).

_Last updated: 2026-11-05, first version._
