"""Gaussian diffusion with x0-prediction, DDIM / DDPM sampling."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
import tqdm
from torch import nn
from torch.nn import functional as F

POSE_PAD_VALUE = -2.0  # value marking padded pose frames in training batches


def mse_loss_with_ignore(
    pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    """MSE over the elements selected by ``valid_mask``."""
    return F.mse_loss(pred[valid_mask], target[valid_mask])


def betas_for_alpha_bar(
    num_steps: int, alpha_bar: Callable[[float], float], max_beta: float = 0.999
):
    """Discretise a cumulative-alpha function into a beta schedule."""
    betas = [
        min(1 - alpha_bar((i + 1) / num_steps) / alpha_bar(i / num_steps), max_beta)
        for i in range(num_steps)
    ]
    return torch.tensor(betas)


def make_ddim_schedule(total_steps: int, ddim_steps: int) -> np.ndarray:
    """Evenly spaced timesteps in ``[0, total_steps - 1]``."""
    return np.round(np.linspace(0, total_steps - 1, ddim_steps)).astype(int)


class Diffusion(nn.Module):
    """Noise schedule, training loss and samplers.

    Math is identical to upstream ``Diffusion``; ``generator`` (a ``torch.Generator``) is an
    optional addition that makes sampling reproducible without touching global RNG state.
    """

    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor
    alpha_prev_bars: torch.Tensor
    posterior_log_variance_clipped: torch.Tensor

    def __init__(
        self,
        beta_1: float = 1e-4,
        beta_T: float = 0.02,
        T: int = 1000,
        simple_loss: Callable = mse_loss_with_ignore,
        schedule_name: str = "cosine",
        sampling_name: str = "ddim",
        eta: float = 0.0,
        ddim_steps: int = 50,
    ) -> None:
        super().__init__()
        if schedule_name not in ("linear", "cosine"):
            raise ValueError(f"unknown schedule_name: {schedule_name!r}")
        if sampling_name not in ("ddim", "ddpm"):
            raise ValueError(f"unknown sampling_name: {sampling_name!r}")
        self.T = T
        self.get_simple_loss = simple_loss
        self.schedule_name = schedule_name
        self.sampling_name = sampling_name
        self.eta = eta
        self.ddim_steps = ddim_steps

        if schedule_name == "linear":
            betas = torch.linspace(start=beta_1, end=beta_T, steps=T)
        else:
            betas = betas_for_alpha_bar(
                T, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
            )
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_prev_bars = torch.cat([torch.Tensor([1]), alpha_bars[:-1]])
        posterior_variance = betas * (1.0 - alpha_prev_bars) / (1.0 - alpha_bars)
        posterior_log_variance_clipped = torch.log(
            torch.hstack([posterior_variance[1], posterior_variance[1:]])
        )
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_prev_bars", alpha_prev_bars)
        self.register_buffer("posterior_log_variance_clipped", posterior_log_variance_clipped)

    # ------------------------------------------------------------------ training
    def forward(
        self,
        model: nn.Module,
        poses: torch.Tensor,
        frame_label: torch.Tensor,
        frame_idx: torch.Tensor,
        timesteps: int | None = None,
        get_losses: bool = False,
    ) -> list[torch.Tensor]:
        """Predict ``x0``; with ``timesteps=None`` first noises ``poses`` at random steps.

        Returns ``[pred_x0]`` or ``[pred_x0, loss]`` when ``get_losses`` is set.
        """
        B = frame_label.shape[0]
        device = frame_label.device
        if timesteps is None:
            t = torch.randint(0, len(self.alpha_bars), (B,)).to(device)
            a_bar = self.alpha_bars[t][:, None, None, None]
            eps = torch.randn_like(poses)
            x_t = torch.sqrt(a_bar) * poses + torch.sqrt(1 - a_bar) * eps
        else:
            t = torch.full((B,), timesteps, dtype=torch.long, device=device)
            x_t = poses

        pred_x0 = model(t, x_t, frame_label, frame_idx)["output"]
        out = [pred_x0]
        if get_losses:
            out.append(self.get_loss(pred_x0, poses.detach()))
        return out

    def get_loss(self, pred_x0: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.get_simple_loss(pred_x0, target, target != POSE_PAD_VALUE)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sampling(
        self,
        model: nn.Module,
        frame_label: torch.Tensor,
        frame_idx: torch.Tensor,
        njoints: int = 21,
        pose_dim: int = 3,
        generator: torch.Generator | None = None,
        progress: bool = True,
    ) -> torch.Tensor:
        """Sample poses ``(B, L, njoints, pose_dim)`` conditioned on ``frame_label``.

        ``generator`` must be a CPU generator; noise is drawn on CPU and moved to the device,
        so results do not depend on the device.
        """
        shape = (len(frame_label), len(frame_label[0]), njoints, pose_dim)
        x = torch.randn(shape, generator=generator).to(frame_label.device)
        loop = self._ddim_loop if self.sampling_name == "ddim" else self._ddpm_loop
        return loop(model, x, frame_label, frame_idx, generator, progress)

    def _ddpm_loop(self, model, x, frame_label, frame_idx, generator, progress):
        steps = reversed(range(len(self.alpha_bars)))
        for t in tqdm.tqdm(
            steps, desc="sampling", total=len(self.alpha_bars), disable=not progress
        ):
            if t == 0:
                noise = torch.zeros_like(x)
            else:
                noise = torch.randn(x.shape, generator=generator).to(x.device)
            (pred_x0,) = self.forward(model, x, frame_label, frame_idx, timesteps=t)
            beta, alpha = self.betas[t], self.alphas[t]
            alpha_prev_bar, alpha_bar = self.alpha_prev_bars[t], self.alpha_bars[t]
            coef_x0 = beta * torch.sqrt(alpha_prev_bar) / (1 - alpha_bar)
            coef_xt = (1 - alpha_prev_bar) * torch.sqrt(alpha) / (1 - alpha_bar)
            mean = pred_x0 * coef_x0 + x * coef_xt
            x = mean + torch.exp(0.5 * self.posterior_log_variance_clipped[t]) * noise
        return x

    def _ddim_loop(self, model, x, frame_label, frame_idx, generator, progress):
        schedule = make_ddim_schedule(len(self.alpha_bars), self.ddim_steps)
        eta = self.eta
        for i, t in enumerate(
            tqdm.tqdm(
                reversed(schedule), desc="sampling", total=len(schedule), disable=not progress
            )
        ):
            t_prev = 0 if i == len(schedule) - 1 else schedule[-(i + 2)]
            a_bar, a_bar_prev = self.alpha_bars[t], self.alpha_bars[t_prev]

            (pred_x0,) = self.forward(model, x, frame_label, frame_idx, timesteps=int(t))
            eps_hat = (x - torch.sqrt(a_bar) * pred_x0) / torch.sqrt(1 - a_bar)
            sigma = (
                eta
                * torch.sqrt((1 - a_bar_prev) / (1 - a_bar))
                * torch.sqrt(1 - a_bar / a_bar_prev)
            )
            if eta > 0 and t > 0:
                noise = torch.randn(x.shape, generator=generator).to(x.device)
            else:
                noise = 0.0
            x = (
                torch.sqrt(a_bar_prev) * pred_x0
                + torch.sqrt(1 - a_bar_prev - sigma**2) * eps_hat
                + sigma * noise
            )
        return x
