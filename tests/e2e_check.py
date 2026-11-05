"""Checks every endpoint of a running server on a real GPU. Only needs Python.

python tests/e2e_check.py --url https://localhost:8000 --key $API_KEY --cert certs/cert.pem \
    --lora my_lora.safetensors --model2 stabilityai/stable-diffusion-xl-base-1.0

Saves the images in --out, so you can also look at them. Exit code 1 when a check fails.
"""
import argparse
import base64
import hashlib
import json
import os
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="https://localhost:8000")
parser.add_argument("--key", default=os.environ.get("API_KEY", ""))
parser.add_argument("--cert", help="the node's cert.pem; without it the certificate isn't checked")
parser.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
parser.add_argument("--model2", help="a second model, to test switching and a LoRA that doesn't fit")
parser.add_argument("--lora", help=".safetensors trained for --model")
parser.add_argument("--lora-prompt", default="a red cat on a wooden table, photo",
                    help="prompt that shows the LoRA, with its trigger word; check the images yourself")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--size", default="512x512")
parser.add_argument("--out", default="e2e_output")
args = parser.parse_args()

context = None
if args.url.startswith("https"):
    context = ssl.create_default_context(cafile=args.cert) if args.cert else ssl._create_unverified_context()
AUTH = {"Authorization": f"Bearer {args.key}"}
JSON = {**AUTH, "Content-Type": "application/json"}
failures = []
os.makedirs(args.out, exist_ok=True)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def call(method, path, data=None, headers=None):
    headers = AUTH if headers is None else headers
    request = urllib.request.Request(args.url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, context=context, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def code_of(result):
    return result[1].get("error", {}).get("code")


def post_job(path, data=None, headers=None, watch=None):
    """The client from the README: post, then poll while the answer is 202."""
    status, body = call("POST", path, data, headers)
    first = (status, body.get("status"))
    while status == 202:
        if watch is not None:
            watch.add(body["status"])
        time.sleep(1)
        status, body = call("GET", f"/v1/images/generations/{body['id']}")
    return status, body, first


def generate(watch=None, **fields):
    width, height = args.size.split("x")
    body = {"model": args.model, "prompt": "a red cat on a wooden table, photo", "seed": 42,
            "steps": args.steps, "width": int(width), "height": int(height), **fields}
    started = time.time()
    status, payload, first = post_job("/v1/images/generations", json.dumps(body).encode(), JSON, watch)
    return status, payload, first, time.time() - started


def png_of(payload, name):
    raw = base64.b64decode(payload["data"][0]["b64_json"])
    with open(os.path.join(args.out, f"{name}.png"), "wb") as file:
        file.write(raw)
    return raw


# --- Without a GPU job ---
result = call("GET", "/health", headers={})
check("GET /health needs no key", result == (200, {"status": "ok"}), str(result))
result = call("GET", "/v1/status", headers={})
check("no key gives 401", result[0] == 401 and code_of(result) == "invalid_api_key")
result = call("GET", "/v1/status", headers={"Authorization": "Bearer wrong"})
check("wrong key gives 401", result[0] == 401)
result = call("GET", "/v1/nope")
check("unknown route has the error shape", result[0] == 404 and code_of(result) == "not_found")

status, body = call("GET", "/v1/status")
check("GET /v1/status answers", status == 200 and {"state", "loaded_model", "offload", "queue", "loras", "gpu"} <= set(body), str(body))
check("status sees the GPU", bool(body.get("gpu", {}).get("name")), str(body.get("gpu")))
status, body = call("GET", "/v1/models")
check("GET /v1/models answers", status == 200 and body["object"] == "list", str(body)[:200])

for label, fields in {"path as model": {"model": "../../etc/passwd"}, "URL as model": {"model": "https://evil.example/x"},
                      "unknown field": {"typo": 1}, "n too high": {"n": 99}, "response_format url": {"response_format": "url"},
                      "bad size": {"size": "big"}, "lora path traversal": {"image_loras": [{"path": "../../etc/passwd"}]}}.items():
    data = json.dumps({"model": args.model, "prompt": "x", **fields}).encode()
    result = call("POST", "/v1/images/generations", data, JSON)
    check(f"refused: {label}", result[0] == 400 and code_of(result) == "invalid_request", str(result[1])[:100])

result = call("POST", "/v1/loras", b"this is not a lora", AUTH)
check("junk upload refused", result[0] == 422 and code_of(result) == "invalid_lora")
result = call("DELETE", "/v1/loras/abc")
check("DELETE with a bad id refused", result[0] == 400)
result = call("GET", "/v1/images/generations/unknown")
check("unknown job is job_not_found", result[0] == 404 and code_of(result) == "job_not_found")
result = call("POST", "/v1/images/generations", json.dumps({"model": args.model, "prompt": "x", "image_loras": [{"path": "a" * 64}]}).encode(), JSON)
check("unknown LoRA is lora_not_found", result[0] == 404 and code_of(result) == "lora_not_found")

# --- First image: may download and load, so polling is exercised ---
states = set()
status, payload, first, seconds = generate(watch=states)
check("POST /v1/images/generations makes an image", status == 200 and bool(payload.get("data")), f"{seconds:.0f}s, first answer {first}, states {sorted(states)}, {str(payload)[:150] if status != 200 else ''}")
if status != 200:
    raise SystemExit(f"Stopping, no image: {payload}")
base = png_of(payload, "1_base")
check("answer is a real PNG of the right size", base[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", base[16:24]) == tuple(map(int, args.size.split("x"))))
check("answer has the OpenAI fields", {"id", "created", "model", "object", "data"} <= set(payload))

status, body = call("GET", "/v1/status")
check("status shows the loaded model", body["loaded_model"] == args.model and body["state"] == "idle", str(body))
print(f"      offload={body['offload']} gpu={body['gpu']}", flush=True)
status, body = call("GET", "/v1/models")
entry = [m for m in body["data"] if m["id"] == args.model]
check("model is listed as downloaded and loaded", bool(entry) and entry[0]["loaded"], str(entry))

status, payload, _, seconds = generate()
check("same seed gives the same image", status == 200 and png_of(payload, "2_same_seed") == base, f"{seconds:.0f}s")
status, payload, _, _ = generate(seed=43)
check("other seed gives another image", status == 200 and png_of(payload, "3_other_seed") != base)
status, payload, _, _ = generate(n=2)
check("n=2 gives two images", status == 200 and len(payload["data"]) == 2)
status, payload, _, _ = generate(size="768x512", width=None, height=None)
check("size field works", status == 200 and struct.unpack(">II", base64.b64decode(payload["data"][0]["b64_json"])[16:24]) == (768, 512), str(payload)[:150] if status != 200 else "")

# --- Queue ---
results = {}
seen_queue = []


def queued(index):
    results[index] = generate(seed=100 + index)


threads = [threading.Thread(target=queued, args=(i,)) for i in range(4)]
for thread in threads:
    thread.start()
while any(thread.is_alive() for thread in threads):
    seen_queue.append(call("GET", "/v1/status")[1]["queue"])
    time.sleep(0.2)
for thread in threads:
    thread.join()
check("4 requests at once all finish", all(results[i][0] == 200 for i in range(4)), str([results[i][0] for i in range(4)]))
check("status shows the waiting requests", max(map(len, seen_queue)) >= 2, f"longest queue {max(map(len, seen_queue))}")

# --- LoRA ---
lora_id = None
if args.lora:
    blob = open(args.lora, "rb").read()
    status, body = call("POST", "/v1/loras", blob, AUTH)
    lora_id = body.get("id")
    check("POST /v1/loras accepts the LoRA", status == 200, str(body)[:150])
    check("LoRA id is its SHA-256", lora_id == hashlib.sha256(blob).hexdigest())
    check("status lists the LoRA", lora_id in call("GET", "/v1/status")[1]["loras"])
    prompt = args.lora_prompt
    status, payload, _, _ = generate(prompt=prompt)
    without = png_of(payload, "4_lora_prompt_without") if status == 200 else None
    status, payload, _, seconds = generate(prompt=prompt, image_loras=[{"path": lora_id, "scale": 1.0}])
    check("image with LoRA is made", status == 200, f"{seconds:.0f}s {str(payload)[:200] if status != 200 else ''}")
    if status == 200:
        check("LoRA changes the image", png_of(payload, "5_with_lora") != without)
        status, payload, _, _ = generate(prompt=prompt, image_loras=[{"path": lora_id, "scale": 0.3}])
        check("LoRA scale changes the image", status == 200 and png_of(payload, "6_with_lora_scale_0.3") != without)
    status, payload, _, _ = generate(prompt=prompt)
    check("next image no longer has the LoRA", status == 200 and png_of(payload, "7_after_lora") == without)
else:
    print("SKIP  LoRA checks: give --lora", flush=True)

# --- A second model ---
if args.model2:
    switch_states = set()
    status, payload, first, seconds = generate(model=args.model2, watch=switch_states, steps=20)
    check("switching to the second model works", status == 200, f"{seconds:.0f}s, states {sorted(switch_states)} {str(payload)[:200] if status != 200 else ''}")
    if status == 200:
        png_of(payload, "8_second_model")
    status, body = call("GET", "/v1/status")
    check("status shows the second model", body["loaded_model"] == args.model2, f"offload={body['offload']} gpu={body['gpu']}")
    if lora_id:
        status, payload, _, _ = generate(model=args.model2, image_loras=[{"path": lora_id, "scale": 1.0}])
        check("LoRA of another model is refused", status == 422 and payload["error"]["code"] == "lora_incompatible", str(payload)[:200])
        status, payload, _, _ = generate(model=args.model2, steps=2)
        check("second model still works after that", status == 200)

# --- Hugging Face errors ---
status, payload, _, _ = generate(model="this-owner-does-not/exist-xyz")
check("model that doesn't exist", status == 404 and payload["error"]["code"] == "model_not_found", str(payload)[:150])
status, payload, _, _ = generate(model="hf-internal-testing/tiny-stable-diffusion-pipe")
check("model without safetensors is refused", status == 400 and payload["error"]["code"] == "model_unsupported", str(payload)[:150])

# --- Cleaning up ---
if lora_id:
    status, body = call("DELETE", f"/v1/loras/{lora_id}")
    check("DELETE /v1/loras removes it", status == 200 and body["deleted"] is True)
    check("status no longer lists it", lora_id not in call("GET", "/v1/status")[1]["loras"])
    check("DELETE can be repeated", call("DELETE", f"/v1/loras/{lora_id}")[1]["deleted"] is False)
    status, payload, _, _ = generate(image_loras=[{"path": lora_id, "scale": 1.0}])
    check("deleted LoRA is lora_not_found", status == 404 and payload["error"]["code"] == "lora_not_found")

status_before = call("GET", "/v1/status")[1]
before = status_before["gpu"]["vram_used_mb"]
status, payload, _ = post_job("/v1/unload")
check("POST /v1/unload answers", status == 200 and payload.get("status") == "unloaded", str(payload))
body = call("GET", "/v1/status")[1]
after = body["gpu"]["vram_used_mb"]
check("unload empties the model", body["loaded_model"] is None and body["offload"] is None)
if status_before["offload"] == "none":  # with offload the model isn't on the GPU between jobs
    check("unload frees VRAM", before is None or after is None or after < before, f"{before} -> {after} MB")
status, payload, _, seconds = generate()
check("generating works again after unload", status == 200 and base64.b64decode(payload["data"][0]["b64_json"]) == base, f"{seconds:.0f}s")

print(f"\n{'ALL CHECKS PASSED' if not failures else str(len(failures)) + ' FAILED: ' + ', '.join(failures)}")
raise SystemExit(1 if failures else 0)
