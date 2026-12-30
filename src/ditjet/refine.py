"""Optional same-size Euler refinement of the generated H3 video rows."""

import itertools

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep


def refine_plan(pipe, state, opts, device):
    """Keep audio clean and use H3's original clock for all reference rows."""
    if not opts.refine_steps:
        return [], []
    sigmas = torch.linspace(
        opts.refine_sigma, 0, opts.refine_steps + 1, dtype=torch.float64
    ).tolist()
    video = state.get("video_indices").cpu()
    audio = state.get("audio_indices").cpu()
    plan = []
    for sigma in sigmas[:-1]:
        t = 1 - sigma
        pair = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            video,
            audio,
            state.get("num_condition_video_rows", 0),
            state.get("num_condition_audio_rows", 0),
            state.get("text_indices").numel(),
            t,
            1.0,
            max(t, pipe.keyframe_noise_aug),
            1.0,
        )
        plan.append(tuple(v.to(device) for v in pair))
    return sigmas, plan


def refine_video(pipe, block, state, opts, sigmas, plan):
    # Avoid rebuilding the text refiner, weight slots and prompt cache. The
    # second pass has no solver history or audio updates from the first pass.
    denoiser = block.sub_blocks["denoiser"]
    inputs = denoiser.get_block_state(state)
    inputs.row_timestep_plan = plan
    n = state.get("num_condition_video_rows", 0)
    target = inputs.latents[n:]
    rng = torch.Generator(device="cpu").manual_seed(opts.seed ^ 0x5A17)
    noise = torch.randn(target.shape, generator=rng).to(target.device)
    target.lerp_(noise.to(target.dtype), sigmas[0])
    for i, (current, nxt) in enumerate(itertools.pairwise(sigmas)):
        _, inputs = denoiser(pipe, inputs, i=i, t=1 - current)
        target.add_(inputs.noise_pred[0, n:].float(), alpha=current - nxt)
    state.set("latents", inputs.latents)
