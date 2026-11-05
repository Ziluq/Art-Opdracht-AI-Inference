"""API, queue and safety tests with a fake pipeline: no GPU, torch or network needed."""
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.numpy import save_file

import numpy as np
import server

MODEL_A = "org/model-a"
MODEL_B = "org/model-b"
AUTH = {"Authorization": "Bearer secret"}


class FakePipe:
    """Records every call. `oom_on` makes it fail at chosen offload levels, like a too-small GPU."""

    def __init__(self, world, model):
        self.world, self.model, self.level, self.adapters = world, model, None, []

    def __call__(self, prompt, num_images_per_prompt=1, width=None, height=None,
                 num_inference_steps=None, generator=None):
        world = self.world
        with world.lock:
            world.active += 1
            world.max_active = max(world.max_active, world.active)
        try:
            world.calls.append({"prompt": prompt, "model": self.model, "adapters": list(self.adapters),
                                "steps": num_inference_steps, "width": width, "n": num_images_per_prompt})
            if world.gate is not None:
                world.started.set()
                world.gate.wait(5)
            if self.level in world.generate_oom_levels:
                raise RuntimeError("HIP out of memory")
            if world.generate_error:
                raise ValueError("boom")
            return type("Out", (), {"images": [Image.new("RGB", (8, 8))] * num_images_per_prompt})
        finally:
            with world.lock:
                world.active -= 1

    def load_lora_weights(self, state_dict, adapter_name):
        if "bad" in state_dict:
            raise ValueError("shape mismatch")
        if "ignored" not in state_dict:
            self.adapters.append(adapter_name)

    def get_list_adapters(self):
        return {"transformer": list(self.adapters)}

    def set_adapters(self, names, adapter_weights):
        self.world.scales.append(adapter_weights)

    def unload_lora_weights(self):
        if self.world.detach_error:
            raise RuntimeError("cannot detach")
        self.adapters.clear()


class World:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.max_active = 0
        self.calls, self.loads, self.scales, self.levels = [], [], [], []
        self.gate = None
        self.started = threading.Event()
        self.place_oom_levels, self.generate_oom_levels = set(), set()
        self.generate_error = self.detach_error = False
        self.load_error = None
        self.free_space = 10**12
        self.pipes = []


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    monkeypatch.setattr(server, "API_KEY", "secret")
    monkeypatch.setattr(server, "LORA_DIR", tmp_path / "loras")
    monkeypatch.setattr(server, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "loras").mkdir()
    (tmp_path / "models" / "hub").mkdir(parents=True)
    monkeypatch.setattr(server, "WAIT_SECONDS", 2)
    monkeypatch.setattr(server, "engine", server.Engine())
    monkeypatch.setattr(server, "executor", server.ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(server, "jobs", {})
    monkeypatch.setattr(server, "pending", server.deque())
    monkeypatch.setattr(server, "running", None)

    def load_pipeline(model, local_only):
        w.loads.append((model, local_only))
        if w.load_error:
            raise w.load_error
        # What from_pretrained does: the download lands in the HF cache.
        (tmp_path / "models" / "hub" / f"models--{model.replace('/', '--')}").mkdir(exist_ok=True)
        w.pipes.append(FakePipe(w, model))
        return w.pipes[-1]

    def place_on_gpu(pipe, level):
        pipe.level = level
        w.levels.append(level)
        if level in w.place_oom_levels:
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(server, "load_pipeline", load_pipeline)
    monkeypatch.setattr(server, "place_on_gpu", place_on_gpu)
    monkeypatch.setattr(server, "free_gpu_memory", lambda: None)
    monkeypatch.setattr(server, "make_generator", lambda seed: f"gen{seed}")
    monkeypatch.setattr(server, "check_repo", lambda model: None)
    monkeypatch.setattr(server, "free_lora_space", lambda: w.free_space)
    monkeypatch.setattr(server, "gpu_info", lambda: {"name": "fake"})
    monkeypatch.setattr(server, "read_lora", lambda path: dict.fromkeys(path.read_bytes().split(b"|")[0].decode().split(",")))
    monkeypatch.setattr(server, "_validate_safetensors", lambda path: None)
    monkeypatch.setattr(server, "cached_models", lambda: {
        p.name.removeprefix("models--").replace("--", "/"): 2**21 for p in (tmp_path / "models" / "hub").iterdir()})
    yield w
    if w.gate:
        w.gate.set()
    server.executor.shutdown(wait=True)


@pytest.fixture
def client(world):
    return TestClient(server.app, headers=AUTH)


def body(**extra):
    return {"model": MODEL_A, "prompt": "a cat", **extra}


def upload(client, keys="good", tag=b""):
    response = client.post("/v1/loras", content=keys.encode() + b"|" + tag)
    assert response.status_code == 200, response.text
    return response.json()["id"]


def block_worker(client, world):
    """Occupy the worker so everything after it waits in the queue."""
    world.gate = threading.Event()
    threads = [threading.Thread(target=client.post, args=("/v1/images/generations",), kwargs={"json": body(prompt="first")})]
    threads[0].start()
    assert world.started.wait(5)
    return threads[0]


def error_code(response):
    return response.json()["error"]["code"]


# --- Auth and input validation ---

def test_api_key_is_required(world):
    client = TestClient(server.app)
    assert client.get("/health").status_code == 200
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        response = client.get("/v1/status", headers=headers)
        assert response.status_code == 401 and error_code(response) == "invalid_api_key"


def test_empty_api_key_rejects_everything(world, monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "")
    assert TestClient(server.app).get("/v1/status", headers={"Authorization": "Bearer "}).status_code == 401


@pytest.mark.parametrize("model", ["../x", "https://evil.example/x", "/etc/passwd", "a/..", "justname", "a/b/c", ""])
def test_model_must_be_owner_slash_name(client, world, model):
    response = client.post("/v1/images/generations", json=body(model=model))
    assert response.status_code == 400 and error_code(response) == "invalid_request"
    assert world.loads == []


@pytest.mark.parametrize("extra", [
    {"typo_field": 1}, {"n": 99}, {"steps": 0}, {"width": 4096}, {"width": 1001}, {"prompt": ""},
    {"prompt": "x" * 4001}, {"size": "big"}, {"size": "1024x1024", "width": 512}, {"response_format": "url"},
    {"image_loras": [{"path": "../../etc/passwd"}]}, {"image_loras": [{"path": "a" * 64, "scale": 9}]},
    {"image_loras": [{"path": "a" * 64}] * 4},
])
def test_bad_requests_are_refused(client, world, extra):
    response = client.post("/v1/images/generations", json=body(**extra))
    assert response.status_code == 400 and error_code(response) == "invalid_request"


def test_validation_error_does_not_echo_the_prompt(client):
    response = client.post("/v1/images/generations", json=body(prompt="geheim" * 1000))
    assert "geheim" not in response.text


def test_size_becomes_width_and_height(client, world):
    assert client.post("/v1/images/generations", json=body(size="512x768")).status_code == 200
    assert world.calls[0]["width"] == 512


def test_size_null_is_ignored_as_openai_clients_may_send_it(client, world):
    assert client.post("/v1/images/generations", json=body(size=None)).status_code == 200


# --- Generating ---

def test_generate_returns_openai_shape(client, world):
    response = client.post("/v1/images/generations", json=body(n=2, seed=1, steps=3))
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list" and payload["model"] == MODEL_A and payload["created"]
    assert [d["index"] for d in payload["data"]] == [0, 1] and payload["data"][0]["b64_json"]
    assert world.calls[0]["steps"] == 3 and world.calls[0]["n"] == 2


def test_field_the_model_does_not_know_is_an_error(client, world):
    # FakePipe has no guidance_scale, like some real pipelines.
    response = client.post("/v1/images/generations", json=body(guidance_scale=2.0))
    assert response.status_code == 400 and error_code(response) == "unsupported_param"


def test_unset_fields_keep_the_models_own_defaults(client, world):
    client.post("/v1/images/generations", json=body())
    assert world.calls[0]["steps"] is None and world.calls[0]["width"] is None


def test_slow_job_answers_202_then_result_via_get(client, world, monkeypatch):
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.05)
    world.gate = threading.Event()
    response = client.post("/v1/images/generations", json=body())
    assert response.status_code == 202
    payload = response.json()
    assert payload["status"] == "generating" and payload["data"] == []
    assert client.get(f"/v1/images/generations/{payload['id']}").status_code == 202
    world.gate.set()
    server.jobs[payload["id"]].future.result(5)
    done = client.get(f"/v1/images/generations/{payload['id']}")
    assert done.status_code == 200 and done.json()["data"]


def test_failure_of_a_slow_job_comes_back_via_get(client, world, monkeypatch):
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.05)
    world.gate = threading.Event()
    world.generate_error = True
    job_id = client.post("/v1/images/generations", json=body()).json()["id"]
    world.gate.set()
    server.jobs[job_id].future.result(5)
    response = client.get(f"/v1/images/generations/{job_id}")
    assert response.status_code == 500 and error_code(response) == "generation_failed"


def test_server_keeps_working_after_a_failed_job(client, world):
    world.generate_error = True
    assert client.post("/v1/images/generations", json=body()).status_code == 500
    world.generate_error = False
    assert client.post("/v1/images/generations", json=body()).status_code == 200


def test_unknown_and_expired_jobs_are_not_found(client, world, monkeypatch):
    response = client.get("/v1/images/generations/nope")
    assert response.status_code == 404 and error_code(response) == "job_not_found"
    job_id = client.post("/v1/images/generations", json=body()).json()["id"]
    monkeypatch.setattr(server, "RESULT_TTL_SECONDS", -1)
    client.post("/v1/images/generations", json=body())  # new jobs clean up old ones
    assert error_code(client.get(f"/v1/images/generations/{job_id}")) == "job_not_found"


# --- Queue ---

def test_jobs_run_in_order_and_never_together(client, world, monkeypatch):
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    first = block_worker(client, world)
    ids = [client.post("/v1/images/generations", json=body(prompt=f"p{i}")).json() for i in range(3)]
    assert [job["queue_position"] for job in ids] == [1, 2, 3]
    assert [job["status"] for job in ids] == ["queued"] * 3
    world.gate.set()
    first.join()
    for job in ids:
        server.jobs[job["id"]].future.result(5)
    assert [call["prompt"] for call in world.calls] == ["first", "p0", "p1", "p2"]
    assert world.max_active == 1


def test_the_real_worker_pool_runs_one_job_at_a_time():
    assert server.executor._max_workers == 1


def test_full_queue_is_refused(client, world, monkeypatch):
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    monkeypatch.setattr(server, "MAX_QUEUE", 2)
    first = block_worker(client, world)
    for _ in range(2):
        assert client.post("/v1/images/generations", json=body()).status_code == 202
    response = client.post("/v1/images/generations", json=body())
    assert response.status_code == 503 and error_code(response) == "queue_full"
    assert response.headers["retry-after"] == "30"
    world.gate.set()
    first.join()


def test_abandoned_waiting_job_is_skipped(client, world, monkeypatch):
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    first = block_worker(client, world)
    job_id = client.post("/v1/images/generations", json=body(prompt="abandoned")).json()["id"]
    server.jobs[job_id].last_seen -= server.ABANDON_SECONDS + 1
    world.gate.set()
    first.join()
    server.jobs[job_id].future.result(5)
    assert "abandoned" not in [call["prompt"] for call in world.calls]
    assert error_code(client.get(f"/v1/images/generations/{job_id}")) == "job_not_found"


def test_status_shows_model_queue_and_state(client, world, monkeypatch):
    idle = client.get("/v1/status").json()
    assert idle["state"] == "idle" and idle["loaded_model"] is None and idle["queue"] == []
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    first = block_worker(client, world)
    job_id = client.post("/v1/images/generations", json=body(model=MODEL_B)).json()["id"]
    busy = client.get("/v1/status").json()
    assert busy["state"] == "generating" and busy["loaded_model"] == MODEL_A
    assert busy["queue"] == [MODEL_B] and busy["offload"] == "none" and busy["gpu"] == {"name": "fake"}
    world.gate.set()
    first.join()
    server.jobs[job_id].future.result(5)


def test_unload_frees_the_model_and_waits_its_turn(client, world, monkeypatch):
    client.post("/v1/images/generations", json=body())
    assert server.engine.pipe is not None
    response = client.post("/v1/unload")
    assert response.status_code == 200 and response.json()["status"] == "unloaded"
    assert server.engine.pipe is None and client.get("/v1/status").json()["loaded_model"] is None


# --- Models ---

def test_model_reloads_only_when_it_changes(client, world):
    for model in (MODEL_A, MODEL_A, MODEL_B, MODEL_B, MODEL_A):
        assert client.post("/v1/images/generations", json=body(model=model)).status_code == 200
    assert [model for model, _ in world.loads] == [MODEL_A, MODEL_B, MODEL_A]


def test_models_lists_only_completed_downloads(client, world, tmp_path):
    assert client.get("/v1/models").json() == {"object": "list", "data": []}
    # A download that failed halfway does appear in the HF cache.
    world.load_error = OSError("connection lost")
    (tmp_path / "models" / "hub" / "models--org--half").mkdir()
    response = client.post("/v1/images/generations", json=body(model="org/half"))
    assert response.status_code == 502 and error_code(response) == "model_download_failed"
    assert client.get("/v1/models").json()["data"] == []

    world.load_error = None
    client.post("/v1/images/generations", json=body())
    assert client.get("/v1/models").json()["data"] == [
        {"id": MODEL_A, "object": "model", "size_mb": 2, "loaded": True}]


def test_downloaded_model_never_needs_hugging_face(client, world):
    client.post("/v1/images/generations", json=body())
    client.post("/v1/images/generations", json=body(model=MODEL_B))
    client.post("/v1/images/generations", json=body())
    assert world.loads == [(MODEL_A, False), (MODEL_B, False), (MODEL_A, True)]


def test_model_removed_from_cache_is_downloaded_again(client, world, tmp_path):
    client.post("/v1/images/generations", json=body())
    client.post("/v1/unload")
    (tmp_path / "models" / "hub" / "models--org--model-a").rmdir()
    assert client.post("/v1/images/generations", json=body()).status_code == 200
    assert world.loads[-1] == (MODEL_A, False)


def test_failed_redownload_after_cache_removal_is_not_seen_as_complete(client, world, tmp_path):
    client.post("/v1/images/generations", json=body())
    client.post("/v1/unload")
    (tmp_path / "models" / "hub" / "models--org--model-a").rmdir()
    world.load_error = OSError("connection lost")

    def half_download(model, local_only):
        (tmp_path / "models" / "hub" / "models--org--model-a").mkdir(exist_ok=True)
        raise world.load_error

    server.load_pipeline, original = half_download, server.load_pipeline
    try:
        assert error_code(client.post("/v1/images/generations", json=body())) == "model_download_failed"
    finally:
        server.load_pipeline = original
    assert client.get("/v1/models").json()["data"] == []
    world.load_error = None
    assert client.post("/v1/images/generations", json=body()).status_code == 200
    assert world.loads[-1] == (MODEL_A, False)


def test_damaged_cache_is_downloaded_again_instead_of_failing_forever(client, world, monkeypatch):
    client.post("/v1/images/generations", json=body())
    client.post("/v1/unload")
    original = server.load_pipeline

    def broken_cache(model, local_only):
        if local_only:
            raise OSError("Cannot find an appropriate cached snapshot folder")
        return original(model, local_only)

    monkeypatch.setattr(server, "load_pipeline", broken_cache)
    assert client.post("/v1/images/generations", json=body()).status_code == 200
    assert world.loads[-1] == (MODEL_A, False)
    assert client.get("/v1/models").json()["data"][0]["id"] == MODEL_A


def test_status_reports_downloading_while_loading_a_new_model(client, world, monkeypatch):
    seen = []
    original = server.load_pipeline

    def spying(model, local_only):
        seen.append(client.get("/v1/status").json())
        return original(model, local_only)

    monkeypatch.setattr(server, "load_pipeline", spying)
    client.post("/v1/images/generations", json=body())
    assert seen[0]["state"] == "downloading" and seen[0]["loaded_model"] == MODEL_A


@pytest.mark.parametrize("exc_name,status,code", [
    ("GatedRepoError", 403, "model_gated"),
    ("RepositoryNotFoundError", 404, "model_not_found"),
])
def test_hugging_face_errors_are_explained(client, world, exc_name, status, code):
    # diffusers wraps these in an OSError, so the cause chain must be followed.
    inner = type(exc_name, (Exception,), {})("nope")
    try:
        try:
            raise inner
        except Exception as e:
            raise OSError("Cannot load model") from e
    except OSError as wrapped:
        world.load_error = wrapped
    response = client.post("/v1/images/generations", json=body())
    assert response.status_code == status and error_code(response) == code


def test_full_disk_during_download_is_reported(client, world):
    import errno
    world.load_error = OSError(errno.ENOSPC, "No space left on device")
    response = client.post("/v1/images/generations", json=body())
    assert response.status_code == 507 and error_code(response) == "disk_full"


def test_unsupported_repo_is_refused_before_downloading(client, world, monkeypatch):
    def refuse(model):
        raise server.ApiError(400, "model_unsupported", "no")
    monkeypatch.setattr(server, "check_repo", refuse)
    response = client.post("/v1/images/generations", json=body())
    assert error_code(response) == "model_unsupported" and world.loads == []


# --- Out of memory: the ladder that makes 16 GB nodes work without settings ---

def test_oom_while_loading_moves_to_next_offload_level_and_is_remembered(client, world):
    world.place_oom_levels = {0}
    assert client.post("/v1/images/generations", json=body()).status_code == 200
    assert world.levels == [0, 1]
    assert client.get("/v1/status").json()["offload"] == "model"
    client.post("/v1/images/generations", json=body())
    assert world.levels == [0, 1]  # second request: no reload and no failed attempt


def test_model_that_does_not_fit_is_not_tried_again_for_a_new_image_size(client, world):
    world.place_oom_levels = {0}
    client.post("/v1/images/generations", json=body(size="512x512"))
    client.post("/v1/images/generations", json=body(size="768x512"))
    assert world.levels == [0, 1] and len(world.loads) == 2


def test_same_or_larger_image_skips_a_level_that_ran_out_of_memory(client, world):
    # As on Windows: loading always works, only generating runs out of memory.
    world.generate_oom_levels = {0}
    client.post("/v1/images/generations", json=body(size="512x512"))
    client.post("/v1/images/generations", json=body(size="768x512"))
    client.post("/v1/images/generations", json=body(size="512x768"))
    assert world.levels == [0, 1] and len(world.loads) == 2


def test_oom_while_generating_moves_up_and_retries_the_same_request(client, world):
    world.generate_oom_levels = {0, 1}
    response = client.post("/v1/images/generations", json=body(prompt="same"))
    assert response.status_code == 200 and world.levels == [0, 1, 2]
    assert [call["prompt"] for call in world.calls] == ["same"] * 3


def test_oom_on_all_levels_is_an_error_and_server_survives(client, world):
    world.place_oom_levels = {0, 1, 2}
    response = client.post("/v1/images/generations", json=body())
    assert response.status_code == 503 and error_code(response) == "gpu_out_of_memory"
    assert server.engine.pipe is None
    world.place_oom_levels = set()
    assert client.post("/v1/images/generations", json=body()).status_code == 200


def test_one_huge_image_does_not_slow_later_small_ones(client, world):
    world.generate_oom_levels = {0}
    client.post("/v1/images/generations", json=body(size="2048x2048"))
    world.generate_oom_levels = set()
    client.post("/v1/images/generations", json=body(size="512x512"))
    assert client.get("/v1/status").json()["offload"] == "none"


def test_unload_forgets_learned_levels(client, world):
    world.place_oom_levels = {0}
    client.post("/v1/images/generations", json=body())
    client.post("/v1/unload")
    world.place_oom_levels = set()
    client.post("/v1/images/generations", json=body())
    assert client.get("/v1/status").json()["offload"] == "none"


@pytest.mark.parametrize("message,expected", [
    ("CUDA out of memory. Tried to allocate", True), ("HIP out of memory", True), ("shape mismatch", False)])
def test_is_oom_recognises_nvidia_and_amd(message, expected):
    assert server.is_oom(RuntimeError(message)) is expected


# --- LoRA ---

def test_lora_is_used_with_its_scale_and_removed_afterwards(client, world):
    lora_id = upload(client)
    response = client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id, "scale": 0.7}]))
    assert response.status_code == 200
    assert world.calls[0]["adapters"] == ["lora0"] and world.scales == [[0.7]]
    assert world.pipes[0].adapters == []


def test_lora_of_one_student_never_reaches_the_next_after_a_failed_job(client, world):
    lora_id = upload(client)
    world.generate_error = True
    assert client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id}])).status_code == 500
    world.generate_error = False
    assert client.post("/v1/images/generations", json=body(prompt="next")).status_code == 200
    assert world.calls[-1]["prompt"] == "next" and world.calls[-1]["adapters"] == []


def test_model_is_dropped_when_a_lora_cannot_be_removed(client, world):
    lora_id = upload(client)
    world.detach_error = True
    assert client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id}])).status_code == 200
    assert server.engine.pipe is None
    world.detach_error = False
    client.post("/v1/images/generations", json=body())
    assert world.calls[-1]["adapters"] == [] and len(world.loads) == 2


def test_oom_with_a_lora_retries_with_the_lora(client, world):
    lora_id = upload(client)
    world.generate_oom_levels = {0}
    assert client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id}])).status_code == 200
    assert [call["adapters"] for call in world.calls] == [["lora0"], ["lora0"]]


@pytest.mark.parametrize("keys", ["bad", "ignored"])
def test_lora_that_does_not_fit_is_an_error_not_a_silent_miss(client, world, keys):
    lora_id = upload(client, keys)
    response = client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id}]))
    assert response.status_code == 422 and error_code(response) == "lora_incompatible"
    assert world.calls == []


def test_unknown_lora_asks_for_upload(client, world):
    response = client.post("/v1/images/generations", json=body(image_loras=[{"path": "a" * 64}]))
    assert response.status_code == 404 and error_code(response) == "lora_not_found"


def test_lora_deleted_while_queued_asks_for_upload(client, world, monkeypatch):
    lora_id = upload(client)
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    first = block_worker(client, world)
    job_id = client.post("/v1/images/generations", json=body(image_loras=[{"path": lora_id}])).json()["id"]
    client.delete(f"/v1/loras/{lora_id}")
    world.gate.set()
    first.join()
    server.jobs[job_id].future.result(5)
    assert error_code(client.get(f"/v1/images/generations/{job_id}")) == "lora_not_found"


def test_upload_is_content_addressed_and_listed_and_deleted(client, world):
    first, again = upload(client), upload(client)
    assert first == again and len(first) == 64
    assert client.get("/v1/status").json()["loras"] == [first]
    response = client.delete(f"/v1/loras/{first}")
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert client.get("/v1/status").json()["loras"] == []
    assert client.delete(f"/v1/loras/{first}").json()["deleted"] is False  # safe to repeat


@pytest.mark.parametrize("bad_id", ["..%2F..%2Fetc%2Fpasswd", "abc", "Z" * 64, ".hidden"])
def test_delete_refuses_ids_that_are_not_hashes(client, world, bad_id):
    response = client.delete(f"/v1/loras/{bad_id}")
    assert response.status_code in (400, 404)
    if response.status_code == 400:
        assert error_code(response) == "invalid_request"


def test_unknown_route_uses_the_same_error_shape(client):
    response = client.get("/v1/nope")
    assert response.status_code == 404 and error_code(response) == "not_found"
    response = client.get("/v1/loras")
    assert response.status_code == 405 and error_code(response) == "invalid_request"


def test_upload_needs_real_length_and_respects_the_limit(client, world, monkeypatch):
    monkeypatch.setattr(server, "MAX_LORA_BYTES", 10)
    response = client.post("/v1/loras", content=b"x" * 11)
    assert response.status_code == 413 and error_code(response) == "lora_too_large"
    assert list(server.LORA_DIR.iterdir()) == []


def test_upload_without_length_is_refused(client, world):
    def chunks():
        yield b"x"
    response = client.post("/v1/loras", content=chunks())
    assert response.status_code == 411 and error_code(response) == "length_required"


def test_invalid_upload_leaves_nothing_behind(client, world, monkeypatch):
    def refuse(path):
        raise server.ApiError(422, "invalid_lora", "no")
    monkeypatch.setattr(server, "_validate_safetensors", refuse)
    response = client.post("/v1/loras", content=b"not a lora")
    assert response.status_code == 422 and error_code(response) == "invalid_lora"
    assert list(server.LORA_DIR.iterdir()) == []


def test_upload_that_can_never_fit_removes_nothing(client, world):
    first = upload(client, tag=b"1")
    world.free_space = 0
    response = client.post("/v1/loras", content=b"x" * 10_000)
    assert response.status_code == 507 and error_code(response) == "disk_full"
    assert client.get("/v1/status").json()["loras"] == [first]


def test_eviction_removes_only_as_much_as_needed_oldest_first(client, world, monkeypatch):
    oldest = upload(client, tag=b"1")
    time.sleep(0.02)
    newest = upload(client, tag=b"2")
    readings = iter([0, 0, 10**9])  # capacity check, full, then room after removing one file
    monkeypatch.setattr(server, "free_lora_space", lambda: next(readings))
    third = upload(client, tag=b"3")
    assert sorted(client.get("/v1/status").json()["loras"]) == sorted([newest, third])
    assert oldest not in client.get("/v1/status").json()["loras"]


def test_real_safetensors_validation(tmp_path):
    good = tmp_path / "good.safetensors"
    save_file({"a": np.zeros((2, 2))}, good)
    server._validate_safetensors(good)
    for name, content in (("junk", b"this is not safetensors"), ("short", b"")):
        bad = tmp_path / name
        bad.write_bytes(content)
        with pytest.raises(server.ApiError) as err:
            server._validate_safetensors(bad)
        assert err.value.code == "invalid_lora"
    empty = tmp_path / "empty.safetensors"
    save_file({}, empty)
    with pytest.raises(server.ApiError):
        server._validate_safetensors(empty)


# --- Start checks ---

def test_is_tmpfs_uses_the_deepest_mount():
    mounts = "overlay / overlay rw 0 0\ntmpfs /loras tmpfs rw 0 0\n/dev/sda1 /loras/disk ext4 rw 0 0\n"
    from pathlib import PurePosixPath as P
    assert server.is_tmpfs(P("/loras"), mounts) is True
    assert server.is_tmpfs(P("/loras/x"), mounts) is True
    assert server.is_tmpfs(P("/loras/disk/x"), mounts) is False
    assert server.is_tmpfs(P("/lorasother"), mounts) is False
    assert server.is_tmpfs(P("/models"), mounts) is False
