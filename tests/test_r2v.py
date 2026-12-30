"""Numerical checks for standalone H3 sampling and ConvRot loading."""

import json

import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def modules():
    from ditjet import convrot, sampling

    return sampling, convrot


@pytest.mark.parametrize("shift", [3, 12])
def test_pdd_reconstructs_offset_heads_and_integrates(modules, shift):
    r2v, omni = modules
    torch.manual_seed(11)
    heads = torch.randn(32, 3, 7)
    packed = heads.clone()
    packed[1:] -= heads[0]
    grid = r2v.pdd_grid(shift)
    result = omni.fuse_heads(packed.flatten(0, 1), grid)
    schedule = r2v.schedule("pdd8", shift)
    schedule.set_timesteps(9)
    assert len(schedule.timesteps) == 8
    assert schedule.sigmas[0].item() == pytest.approx(0.999)
    for i, block in enumerate(heads.split(4)):
        span = grid[4 * i : 4 * i + 5]
        expected = (block * (-span.diff())[:, None, None]).sum(0)
        torch.testing.assert_close(
            (span[0] - span[-1]) * result[i].double(), expected, atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("shift", [3, 12])
def test_res_against_packed_clock(modules, shift):
    r2v, _ = modules
    sampler = r2v.schedule("res20", shift)
    sampler.set_timesteps(21)
    sample = torch.tensor([0.7])
    packed = sample.double()
    old = None
    clean_scale = 12 / shift
    video = torch.tensor(sampler.video, dtype=torch.float64)
    for i, t in enumerate(sampler.timesteps):
        sigma, after = video[i : i + 2]
        velocity = torch.tensor([0.5 + 0.1 * i])
        clean = (sample.double() + sampler.sigmas[i].double() * velocity.double()) * clean_scale
        ratio = after / sigma
        packed = packed * ratio + (1 - ratio) * clean
        if i and after:
            h = (sigma / after).log()
            prev = (video[i - 1] / sigma).log()
            packed += (h + ratio - 1) / prev * (clean - old)
        sample = sampler.step(velocity, t, sample, return_dict=False)[0]
        unpacked = packed / (after + clean_scale * (1 - after))
        torch.testing.assert_close(sample.double(), unpacked, atol=2e-6, rtol=1e-5)
        old = clean


def test_rotation_and_interpolation(modules):
    _, omni = modules
    for group in (16, 64, 256):
        h = omni.rotation(group).float()
        assert torch.equal(h @ h.T, torch.eye(group))
        assert torch.equal(h.sum(1), torch.ones(group))
    table = torch.arange(6.0).reshape(3, 2)
    got = omni.TimeCurve(table)(torch.tensor([0.0, 0.25, 1.0]))
    assert torch.equal(got, torch.tensor([[0.0, 1.0], [1.0, 2.0], [4.0, 5.0]]))


@pytest.mark.parametrize("recipe", ["omniref", "h3-r2v"])
@torch.inference_mode()
def test_small_convrot_mapping(tmp_path, modules, recipe):
    from diffusers import MiniMaxH3Transformer3DModel

    from ditjet import Options
    from ditjet.models import cache_adaln, cache_prompt

    _, omni = modules
    pdd = recipe == "omniref"
    n_steps = 8 if pdd else 20
    torch.manual_seed(17)
    cfg = {
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "hidden_size": 32,
        "num_layers": 1,
        "num_refiner_layers": 1,
        "ffn_dim": 64,
        "text_dim": 32,
        "time_embed_hidden_dim": 32,
        "time_embed_dim": 16,
        "rope_freq_dim": 2,
    }
    net = MiniMaxH3Transformer3DModel(**cfg).bfloat16()
    net.save_config(tmp_path / "transformer_ref")
    data = {"rope.inv_freq": net.rope.inv_freq.float(), "adaln_t_table": torch.randn(9, 8)}
    for key, module in [
        ("video_patch_proj", net.proj_in.float()),
        ("audio_patch_proj", net.audio_proj_in.float()),
        ("condition_proj", net.context_embedder),
        ("token_refiner.final_norm", net.token_refiner.final_norm),
        ("final_layer.norm", net.norm_out.norm),
    ]:
        for name, value in module.state_dict().items():
            data[f"{key}.{name}"] = value
    for dest, width in (("video_out", 96), ("audio_out", 32)):
        rows = (32 if pdd else 1) * width
        data[f"final_layer.{dest}.weight"] = torch.randn(rows, 32)
        data[f"final_layer.{dest}.bias"] = torch.zeros(rows)
    for prefix, width in [("final_layer", 64), ("blocks.0", 576)]:
        data[prefix + ".adaln_proj.linear.weight"] = torch.randn(width, 8).half() / 100
        data[prefix + ".adaln_proj.linear.bias"] = torch.zeros(width).half()
    for prefix in ("token_refiner.blocks.0", "blocks.0"):
        for k, width in (("attn.q_norm", 16), ("attn.k_norm", 16), ("norm1", 32), ("norm2", 32)):
            data[f"{prefix}.{k}.weight"] = torch.ones(width, dtype=torch.bfloat16)
        sizes = {
            "attn.qkv_proj": (96, 32),
            "attn.out_proj": (32, 32),
            "mlp.fc1": (128, 32),
            "mlp.fc2": (32, 64),
        }
        if pdd and prefix == "blocks.0":
            sizes["attn.to_gate_compress"] = (32, 32)
        for k, (n, d) in sizes.items():
            base = f"{prefix}.{k}"
            if not pdd and prefix.startswith("token_refiner"):
                data[base + ".weight"] = torch.randn(n, d, dtype=torch.bfloat16)
                continue
            meta = json.dumps(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
            ).encode()
            data[base + ".comfy_quant"] = torch.tensor(list(meta), dtype=torch.uint8)
            data[base + ".weight"] = torch.randint(-8, 9, (n, d), dtype=torch.int8)
            data[base + ".weight_scale"] = torch.full((n, 1), 0.01)
    path = tmp_path / "fixture.safetensors"
    save_file(data, path)
    idx = torch.tensor([0, 0, 1, 1, 0])
    times = [(torch.tensor([i / n_steps, 0.999]), idx) for i in range(n_steps)]
    state = {
        "latents": torch.ones(2, 96),
        "audio_latents": torch.ones(1, 32),
        "num_condition_video_rows": 1,
        "num_condition_audio_rows": 0,
        "row_timestep_plan": times,
    }
    info = {}
    model = omni.load_convrot(tmp_path, path, state, info, omni=pdd)
    assert state["latents"][0, 0] == 1
    assert state["latents"][1, 0] == (0.999 if pdd else 1.0)
    prompt = torch.randn(1, 2, 32, dtype=torch.bfloat16)
    device = torch.device("cpu")
    cache_prompt(model, prompt, device, Options(), {})
    cache_adaln(model, times, device)
    for t, ids in times:
        v, a = model(
            hidden_states=state["latents"][None],
            audio_hidden_states=state["audio_latents"][None],
            encoder_hidden_states=prompt,
            timestep=t,
            timestep_indices=ids,
            position_ids=torch.zeros(5, 3),
            token_tags=torch.tensor([0, 0, 1, 1, 2]),
            video_indices=torch.tensor([2, 3]),
            text_indices=torch.tensor([0, 1]),
            audio_indices=torch.tensor([4]),
            return_dict=False,
        )
        assert v.shape == (1, 2, 96) and a.shape == (1, 1, 32)
        assert torch.isfinite(v).all() and torch.isfinite(a).all()
    calls = info["omniref" if pdd else "h3_r2v"]["int8_calls"]
    assert calls["torch"] == n_steps * 4 + (4 if pdd else 0)


def test_generate_cli_options(monkeypatch, tmp_path):
    from ditjet import cli
    from ditjet.config import FASTH3

    seen = []
    monkeypatch.setattr(cli, "generate", lambda **kw: seen.append(kw["options"]))
    gen = ["generate", "--prompt", "river", "--output", str(tmp_path / "out.mp4")]
    assert cli.main(gen) == 0
    assert cli.main([*gen, "--sampler", "res20"]) == 0
    assert cli.main([*gen, "--denoiser", FASTH3, "--reference", "image=fox.png"]) == 0
    assert [(o.sampler, o.steps) for o in seen] == [("euler", 50), ("res20", 21), ("pdd8", 9)]
    assert seen[2].reference_image_short_edge == 512


def test_reject_mismatched_settings(tmp_path):
    from ditjet import Options, generate
    from ditjet.config import FASTH3

    for bad in [
        {"denoiser": FASTH3, "sampler": "res20"},
        {"denoiser": FASTH3, "steps": 21},
        {"denoiser": FASTH3, "int8_cache": tmp_path},
        {"denoiser": FASTH3, "quantization": "fp8"},
        {"sampler": "res20", "steps": 50},
        {"sampler": "pdd8"},
        {"sampler": "other"},
        {"denoiser": "foreign"},
    ]:
        with pytest.raises(ValueError):
            Options(**bad)
    with pytest.raises(ValueError, match="reference"):
        generate(tmp_path / "h3", "river", tmp_path / "out.mp4", options=Options(denoiser=FASTH3))


def test_sampler_reset_and_dense_limit(modules):
    sampling, convrot = modules
    res = sampling.schedule("res20", 12)
    with pytest.raises(ValueError):
        res.set_timesteps(20)
    for _ in range(2):
        res.set_timesteps(21)
        assert res.previous is None and res.step_index == 0
        y = res.step(torch.ones(1), res.timesteps[0], torch.zeros(1)).prev_sample
        torch.testing.assert_close(y, (res.sigmas[0] - res.sigmas[1]).view(1))
        assert res.step_index == 1
    with pytest.raises(ValueError):
        sampling.schedule("pdd8", 3).set_timesteps(21)
    state = {"row_timestep_plan": [(None, torch.empty(convrot.SPARSE_THRESHOLD))]}
    with pytest.raises(ValueError, match="packed tokens"):
        convrot.load_convrot(None, None, state, {}, omni=True)
