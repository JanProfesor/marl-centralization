from __future__ import annotations

import torch
import torch.nn as nn


class ValueNorm(nn.Module):
    running_mean: torch.Tensor
    running_mean_sq: torch.Tensor
    debiasing_term: torch.Tensor

    def __init__(self, beta: float = 0.99999, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.beta = beta
        self.register_buffer("running_mean", torch.zeros(()))
        self.register_buffer("running_mean_sq", torch.zeros(()))
        self.register_buffer("debiasing_term", torch.zeros(()))

    def _stats(self):
        d = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / d
        mean_sq = self.running_mean_sq / d
        var = (mean_sq - mean**2).clamp(min=1e-2)
        return mean, var

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1).float()
        batch_mean = x.mean()
        batch_mean_sq = (x**2).mean()
        w = self.beta
        self.running_mean.mul_(w).add_(batch_mean * (1.0 - w))
        self.running_mean_sq.mul_(w).add_(batch_mean_sq * (1.0 - w))
        self.debiasing_term.mul_(w).add_(1.0 - w)

    @torch.no_grad()
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self._stats()
        return (x - mean) / torch.sqrt(var)

    @torch.no_grad()
    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self._stats()
        return x * torch.sqrt(var) + mean
