"""Fixed H3 sampling schedules shared by the video and audio denoisers."""

import math

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3SchedulerOutput


def pdd_grid(shift):
    # 32 integration intervals on the student's [0, 0.999] base clock.
    u = torch.linspace(1.0, 0.0, 33, dtype=torch.float64)
    return 0.999 * shift * u / (1 + (shift - 1) * u)


class PDD8Scheduler(MiniMaxH3Scheduler):
    def set_timesteps(self, num_inference_steps, device=None, **kwargs):
        if num_inference_steps != 9:
            raise ValueError("OmniRef requires eight passes")
        super().set_timesteps(device=device, sigmas=pdd_grid(self.shift)[::4])


class RES20Scheduler(MiniMaxH3Scheduler):
    """H3 data-ward velocities, with RES multistep on the common video clock."""

    def set_timesteps(self, num_inference_steps, device=None, **kwargs):
        if num_inference_steps != 21:
            raise ValueError("RES20 requires twenty passes")
        super().set_timesteps(num_inference_steps, device)
        self.previous = None
        self._step_index = 0
        u = torch.linspace(1, 0, num_inference_steps, dtype=torch.float64)
        self.video = (12 * u / (1 + 11 * u)).tolist()

    def step(self, model_output, timestep, sample, *, return_dict=True, **kwargs):
        i = self._step_index
        current, after = self.video[i : i + 2]
        clean = sample + self.sigmas[i] * model_output
        update = sample + (self.sigmas[i] - self.sigmas[i + 1]) * model_output
        if after and self.previous is not None:
            h = math.log(current / after)
            prev_h = math.log(self.video[i - 1] / current)
            # The packed AV representation scales the clean audio by 12 / 3.
            ratio = 12 / self.shift
            factor = ratio / (ratio * (1 - after) + after)
            update = update + factor * ((h + math.expm1(-h)) / prev_h) * (clean - self.previous)
        self.previous = clean
        self._step_index += 1
        if not return_dict:
            return (update,)
        return MiniMaxH3SchedulerOutput(prev_sample=update)


def schedule(sampler, shift):
    cls = {"res20": RES20Scheduler, "pdd8": PDD8Scheduler}[sampler]
    return cls(shift=shift, shift_provided_sigmas=False)
