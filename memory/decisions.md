# Project Decisions & Conventions

- **API shape**: OpenAI `/v1/images/generations` plus Together's extra fields (`image_loras`, `steps`,
  `width`, `height`, `seed`, `guidance_scale`, `negative_prompt`). Errors in OpenAI's error shape.
- **No timeouts**: always answer within 30 s, with 202 and a job id when not done.
- **LoRA delivery**: backend pushes the file to each node (no URL, no shared folder, nodes can't always
  reach the central app). Stored in tmpfs only, id is the SHA-256.
- **Models**: per request like Ollama, any HF diffusers repo with safetensors. The API key belongs to the
  backend only; the backend decides what students may choose. No allowlist in the server.
- **Node choice is not in the image**: backend uses `/v1/status` and `/v1/models`.
- **Fail closed at start**: no API key, no TLS (unless `ALLOW_HTTP=1`), no tmpfs or no GPU means no start.
- **SSL by a proxy/tunnel elsewhere** (user's choice, 2026-11-10): the compose files set `ALLOW_HTTP=1`, mount no
  certs and bind every port to `STACK_BIND` (default 127.0.0.1). The server's own TLS code stays, unused by compose.
- **Skipped on purpose**: image-to-image, `url` responses, SSE, model pull/delete endpoints, GGUF.
- **Language**: code and code comments in English, README in Dutch.
