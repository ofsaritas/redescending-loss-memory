# -*- coding: utf-8 -*-
"""Synthetic series, windowing and the LSTM and Mamba regressors shared by all experiments.

The series is an AR(2) process with two sinusoids and Gaussian noise. Label
contamination adds Student-t (df = 2) shocks to a random fraction of the targets.
Each model maps a window of seq_len past values to the next value.
"""

import numpy as np
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

try:
    from mamba_ssm import Mamba
    HAVE_MAMBA = True
except Exception as e:
    HAVE_MAMBA = False
    print("mamba_ssm could not be imported:", e)


def make_series(n=6000, contam_frac=0.0, seed=0):
    """Return the clean series x and the (possibly contaminated) targets y."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.zeros(n)
    for i in range(2, n):
        x[i] = 0.6 * x[i - 1] - 0.2 * x[i - 2] + 0.5 * np.sin(2 * np.pi * i / 50) \
               + 0.3 * np.sin(2 * np.pi * i / 17) + 0.05 * rng.standard_normal()
    y = x.copy()
    if contam_frac > 0:
        mask = rng.random(n) < contam_frac
        imp = rng.standard_t(df=2, size=n) * y.std() * 1.5
        y = y.copy()
        y[mask] += imp[mask]
    return x.astype(np.float32), y.astype(np.float32)


def windowize(x, y, seq_len=30):
    """One-step-ahead windows: inputs x[i:i+seq_len], target y[i+seq_len]."""
    Xs, Ys = [], []
    for i in range(len(x) - seq_len):
        Xs.append(x[i:i + seq_len])
        Ys.append(y[i + seq_len])
    return np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32)


class LSTMReg(nn.Module):
    def __init__(self, d_model=32):
        super().__init__()
        self.inp = nn.Linear(1, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (batch, time)
        h = self.inp(x.unsqueeze(-1))
        h, _ = self.lstm(h)
        return self.out(h[:, -1, :]).squeeze(-1)


class MambaReg(nn.Module):
    def __init__(self, d_model=32):
        super().__init__()
        self.inp = nn.Linear(1, d_model)
        self.mamba = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (batch, time)
        h = self.inp(x.unsqueeze(-1))
        h = self.norm(self.mamba(h))
        return self.out(h[:, -1, :]).squeeze(-1)
