# -*- coding: utf-8 -*-
"""Dynamic mixture losses with a per-example persistence counter.

For a batch of residuals e_i the loss computes

    z_i^2   = e_i^2 / (c * p)                      standardised residual
    flag_i  = 1{z_i^2 > 1}                         outlier flag in this pass
    k_i    <- lam * k_i + (1 - lam) * flag_i       persistence counter in [0, 1]
    w_i     = k_i * w_hard + (1 - k_i) * w_soft    mixture weight

and returns mean(0.5 * w_i * e_i^2) with w_i treated as a constant (IRLS form).
The scale p is a running robust estimate and c an optional adaptive threshold.
"""
from __future__ import annotations

import numpy as np


def mad_p(e):
    """Squared MAD scale estimate."""
    med = np.median(e); mad = np.median(np.abs(e - med))
    return float((1.4826 * mad + 1e-12) ** 2)


def iqr_p(e):
    """Squared IQR scale estimate."""
    q1, q3 = np.percentile(e, [25.0, 75.0])
    return float((max(q3 - q1, 1e-12) / 1.349) ** 2)


def winsor_p(e, lo=10.0, hi=90.0):
    """Winsorised second moment."""
    lv, hv = np.percentile(e, [lo, hi])
    return float(np.mean(np.clip(e, lv, hv) ** 2))


def multi_p(e):
    """Median of the MAD, IQR and winsorised scale estimates."""
    return float(np.median([mad_p(e), iqr_p(e), winsor_p(e)]))


class DynamicCKBSeqLoss:
    """Dynamic mixture of a hard redescending weight and a soft weight.

    w_hard = max(1 - z^2, 0) and w_soft = 1 / (1 + |z|).

    Call as loss(yhat, y, idx), where idx holds the indices of the batch
    examples in the training set, so that each counter k_i follows its own
    example across epochs.

    Parameters
    ----------
    n_train : number of training examples (length of the counter vector).
    beta : smoothing factor of the running scale p.
    p_min_frac : lower bound of p as a fraction of its initial value.
    c_base : base threshold.
    k_decay : counter decay lambda; lambda = 0 gives a memoryless weight.
    kr_gain, beta_kr, c_min, c_max : adaptive threshold, which shrinks c as the
        ratio mean(e^2) / p grows.
    adaptive_c : if False, c = c_base throughout.
    scale_estimator : "multi_p" (default) or "mad", the latter being the scale
        used by the static Huber and Tukey baselines.
    """

    def __init__(self, n_train, beta=0.98, p_min_frac=0.2, c_base=21.95, k_decay=0.95,
                 kr_gain=1.5, beta_kr=0.90, c_min=6.0, c_max=64.0,
                 adaptive_c=True, scale_estimator="multi_p"):
        import torch
        self.torch = torch
        self.p = None
        self.p0 = None
        self.excess = None
        self.beta = beta
        self.p_min_frac = p_min_frac
        self.c_base = c_base
        self.k_decay = k_decay
        self.kr_gain = kr_gain
        self.beta_kr = beta_kr
        self.c_min, self.c_max = c_min, c_max
        self.adaptive_c = adaptive_c
        self.scale_estimator = scale_estimator
        self.k = torch.zeros(n_train)

    def __call__(self, yhat, y, idx):
        torch = self.torch
        e = y - yhat
        with torch.no_grad():
            e_np = e.detach().cpu().numpy()
            if self.scale_estimator == "mad":
                p_hat = mad_p(e_np)
            else:
                p_hat = multi_p(e_np)
            if self.p is None:
                self.p = p_hat; self.p0 = max(p_hat, 1e-12)
            else:
                self.p = self.beta * self.p + (1 - self.beta) * p_hat
            self.p = max(self.p, self.p_min_frac * self.p0)
            p = self.p

            if not self.adaptive_c:
                c = self.c_base
            else:
                ex_hat = float(np.mean(e_np ** 2) / max(p_hat, 1e-12) - 1.0)
                self.excess = ex_hat if self.excess is None else \
                    self.beta_kr * self.excess + (1 - self.beta_kr) * ex_hat
                c = float(np.clip(self.c_base / (1.0 + self.kr_gain * max(self.excess, 0.0)),
                                   self.c_min, self.c_max))

            z2 = (e.detach() ** 2) / (c * p + 1e-12)
            flag = (z2 > 1.0).float().cpu()
            k_batch = self.k_decay * self.k[idx] + (1 - self.k_decay) * flag
            self.k[idx] = k_batch
            k = k_batch.to(e.device)

            w_hard = torch.clamp(1.0 - z2, min=0.0)
            w_soft = 1.0 / (1.0 + torch.sqrt(torch.clamp(z2, min=0.0)))
            w = k * w_hard + (1.0 - k) * w_soft

        loss_per_sample = 0.5 * w * e ** 2
        return loss_per_sample.mean()


class DynamicHuberTukeyLoss:
    """Same counter and scale as DynamicCKBSeqLoss, with Huber and Tukey end points.

    w_tukey = (1 - z^2)^2 for z^2 < 1, else 0
    w_huber = min(1, 1 / |z|)

    k_i = 1 gives the Tukey biweight and k_i = 0 the Huber weight.
    Used for the rebuilt mixture in Section 3.3 of the article.
    """

    def __init__(self, n_train, beta=0.98, p_min_frac=0.2, c_base=21.95, k_decay=0.95,
                 kr_gain=1.5, beta_kr=0.90, c_min=6.0, c_max=64.0,
                 adaptive_c=True, scale_estimator="mad"):
        import torch
        self.torch = torch
        self.p = None
        self.p0 = None
        self.excess = None
        self.beta = beta
        self.p_min_frac = p_min_frac
        self.c_base = c_base
        self.k_decay = k_decay
        self.kr_gain = kr_gain
        self.beta_kr = beta_kr
        self.c_min, self.c_max = c_min, c_max
        self.adaptive_c = adaptive_c
        self.scale_estimator = scale_estimator
        self.k = torch.zeros(n_train)

    def __call__(self, yhat, y, idx):
        torch = self.torch
        e = y - yhat
        with torch.no_grad():
            e_np = e.detach().cpu().numpy()
            p_hat = mad_p(e_np) if self.scale_estimator == "mad" else multi_p(e_np)
            if self.p is None:
                self.p = p_hat; self.p0 = max(p_hat, 1e-12)
            else:
                self.p = self.beta * self.p + (1 - self.beta) * p_hat
            self.p = max(self.p, self.p_min_frac * self.p0)
            p = self.p

            if not self.adaptive_c:
                c = self.c_base
            else:
                ex_hat = float(np.mean(e_np ** 2) / max(p_hat, 1e-12) - 1.0)
                self.excess = ex_hat if self.excess is None else \
                    self.beta_kr * self.excess + (1 - self.beta_kr) * ex_hat
                c = float(np.clip(self.c_base / (1.0 + self.kr_gain * max(self.excess, 0.0)),
                                   self.c_min, self.c_max))

            z2 = (e.detach() ** 2) / (c * p + 1e-12)
            flag = (z2 > 1.0).float().cpu()
            k_batch = self.k_decay * self.k[idx] + (1 - self.k_decay) * flag
            self.k[idx] = k_batch
            k = k_batch.to(e.device)

            w_tukey = torch.where(z2 < 1.0, (1.0 - z2) ** 2, torch.zeros_like(z2))
            w_huber = torch.clamp(1.0 / torch.sqrt(torch.clamp(z2, min=1e-12)), max=1.0)
            w = k * w_tukey + (1.0 - k) * w_huber

        loss_per_sample = 0.5 * w * e ** 2
        return loss_per_sample.mean()
