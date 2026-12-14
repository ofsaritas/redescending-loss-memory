# -*- coding: utf-8 -*-
"""Static Huber and Tukey biweight losses used as baselines.

Both use a running MAD scale estimate and fixed constants with 95% Gaussian
efficiency. Call as loss(yhat, y).
"""
from __future__ import annotations

import torch


def _mad_sigma(e: torch.Tensor) -> float:
    med = torch.median(e)
    mad = torch.median(torch.abs(e - med)) * 1.4826
    return float(mad) + 1e-12


class HuberSeqLoss:
    """Huber loss with delta = k * sigma, k = 1.345; sigma is a running MAD estimate."""

    def __init__(self, beta: float = 0.98, k: float = 1.345):
        self.sigma = None
        self.beta = beta
        self.k = k

    def __call__(self, yhat, y):
        e = y - yhat
        with torch.no_grad():
            s = _mad_sigma(e.detach())
            self.sigma = s if self.sigma is None else self.beta * self.sigma + (1 - self.beta) * s
            delta = self.k * self.sigma
        abs_e = e.abs()
        quad = torch.clamp(abs_e, max=delta)
        lin = abs_e - quad
        loss = 0.5 * quad ** 2 + delta * lin
        return loss.mean()


class TukeyBiweightSeqLoss:
    """Tukey biweight loss in IRLS form, w = (1 - u^2)^2 for |u| < 1 and 0 otherwise.

    u = e / (c * sigma) with c = 4.685; sigma is a running MAD estimate.
    """

    def __init__(self, beta: float = 0.98, c: float = 4.685):
        self.sigma = None
        self.beta = beta
        self.c = c

    def __call__(self, yhat, y):
        e = y - yhat
        with torch.no_grad():
            s = _mad_sigma(e.detach())
            self.sigma = s if self.sigma is None else self.beta * self.sigma + (1 - self.beta) * s
            u = e.detach() / (self.c * self.sigma + 1e-12)
            w = torch.where(u.abs() < 1, (1 - u ** 2) ** 2, torch.zeros_like(u))
        loss = 0.5 * w * e ** 2
        return loss.mean()
