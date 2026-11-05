"""The real diffusers and Hugging Face calls on tiny models, on the CPU.

Needs torch, diffusers and internet. Catches what a fake pipeline can't: a diffusers update that
changes how LoRAs load or unload. Skipped when torch or diffusers is missing.
"""
import base64
import functools

import pytest

pytest.importorskip("diffusers")
torch = pytest.importorskip("torch")

import server  # noqa: E402

FLUX = "hf-internal-testing/tiny-flux-pipe"
SDXL = "hf-internal-testing/tiny-sdxl-pipe"
BIN_ONLY = "hf-internal-testing/tiny-stable-diffusion-pipe"


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "LORA_DIR", tmp_path)
    monkeypatch.setattr(server, "place_on_gpu", lambda pipe, level: None)  # stays on the CPU
    return server.Engine()


def generate(engine, loras=(), model=FLUX, prompt="a cat", **extra):
    request = server.GenerateRequest(model=model, prompt=prompt, seed=7, steps=1, width=64, height=64,
                                     image_loras=[{"path": p, "scale": s} for p, s in loras], **extra)
    result = engine.generate(server.Job(model), request)
    return base64.b64decode(result["data"][0]["b64_json"])


def save_lora(state_dict, name):
    from safetensors.torch import save_file

    lora_id = name * 64
    save_file(state_dict, server.LORA_DIR / lora_id)
    return lora_id


def flux_lora(engine, name="a"):
    """A real LoRA in diffusers format on one layer of the tiny transformer."""
    generate(engine)
    layer = engine.pipe.transformer.x_embedder
    down = torch.full((4, layer.in_features), 0.5)
    up = torch.full((layer.out_features, 4), 0.5)
    return save_lora({"transformer.x_embedder.lora_A.weight": down,
                      "transformer.x_embedder.lora_B.weight": up}, name)


def test_model_larger_than_free_vram_is_refused_before_loading_it(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "cpu")
    pipe = server.load_pipeline(FLUX, local_only=False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2**34))
    with pytest.raises(RuntimeError) as err:
        server.place_on_gpu(pipe, 0)
    assert server.is_oom(err.value)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2**34, 2**34))
    server.place_on_gpu(pipe, 0)


def test_lora_changes_the_image_and_is_really_gone_afterwards(engine):
    lora_id = flux_lora(engine)
    before = generate(engine)
    assert generate(engine) == before, "same seed must give the same image"
    with_lora = generate(engine, loras=[(lora_id, 1.0)])
    assert with_lora != before
    assert engine.pipe.get_list_adapters() == {}
    assert generate(engine) == before, "the next image must not contain the LoRA"


def test_lora_scale_is_applied(engine):
    lora_id = flux_lora(engine)
    assert generate(engine, loras=[(lora_id, 0.2)]) != generate(engine, loras=[(lora_id, 1.0)])


def test_two_loras_work_together(engine):
    first, second = flux_lora(engine, "a"), flux_lora(engine, "b")
    assert generate(engine, loras=[(first, 1.0), (second, 1.0)]) != generate(engine, loras=[(first, 1.0)])
    assert engine.pipe.get_list_adapters() == {}


def test_failed_generation_still_removes_the_lora(engine, monkeypatch):
    lora_id = flux_lora(engine)
    before = generate(engine)

    @functools.wraps(type(engine.pipe).__call__)  # keeps the signature the server inspects
    def fail(self, *args, **kwargs):
        raise ValueError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(type(engine.pipe), "__call__", fail)
        with pytest.raises(ValueError):
            generate(engine, loras=[(lora_id, 1.0)])
    assert engine.pipe.get_list_adapters() == {}
    assert generate(engine) == before


@pytest.mark.parametrize("keys", [
    {"transformer.does_not_exist.lora_A.weight": torch.zeros(4, 4),
     "transformer.does_not_exist.lora_B.weight": torch.zeros(4, 4)},
    {"unrelated.key": torch.zeros(4, 4)},
])
def test_lora_that_matches_nothing_is_refused(engine, keys):
    before = generate(engine)
    with pytest.raises(server.ApiError) as err:
        generate(engine, loras=[(save_lora(keys, "c"), 1.0)])
    assert err.value.code == "lora_incompatible"
    assert generate(engine) == before


def test_flux_lora_on_sdxl_is_refused(engine):
    lora_id = flux_lora(engine)
    with pytest.raises(server.ApiError) as err:
        generate(engine, loras=[(lora_id, 1.0)], model=SDXL)
    assert err.value.code == "lora_incompatible"


def test_model_switching_loads_the_right_pipeline_for_each_model(engine):
    generate(engine)
    assert type(engine.pipe).__name__ == "FluxPipeline"
    generate(engine, model=SDXL)
    assert type(engine.pipe).__name__ == "StableDiffusionXLPipeline"
    assert engine.model == SDXL


def test_completed_model_loads_without_hugging_face(engine, monkeypatch):
    generate(engine)
    assert server.is_downloaded(FLUX)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(server, "check_repo", lambda model: pytest.fail("must not contact the hub"))
    engine.unload()
    generate(engine)
    assert FLUX in server.cached_models()


def test_real_check_repo_refuses_what_cannot_load():
    with pytest.raises(server.ApiError) as err:
        server.check_repo(BIN_ONLY)  # only pickle .bin weights: could run code
    assert err.value.code == "model_unsupported"
    server.check_repo(FLUX)


def test_loading_refuses_pickle_weights_even_without_check_repo():
    with pytest.raises(OSError, match="safetensors"):
        server.load_pipeline(BIN_ONLY, local_only=False)


def test_missing_repo_gets_a_clear_error(engine):
    with pytest.raises(server.ApiError) as err:
        generate(engine, model="hf-internal-testing/does-not-exist-xyz")
    assert err.value.code == "model_not_found"
    assert engine.model is None


def test_real_pipeline_accepts_the_parameters_the_server_sends(engine):
    import inspect

    generate(engine)
    params = inspect.signature(engine.pipe.__call__).parameters
    assert {"prompt", "num_images_per_prompt", "width", "height", "num_inference_steps",
            "guidance_scale", "generator"} <= set(params)
