# -*- coding: utf-8 -*-
"""Main comparison (Table 2, Figure 1).

MSE, static Huber, static Tukey and the dynamic mixture are trained on the
LSTM and Mamba regressors at 0, 1, 5, 10 and 20% label contamination with five
seeds. Per-seed test MSE, the dB gain over MSE and one-sided paired Wilcoxon
tests of the mixture against each baseline are saved.
Output: results/lstm_mamba_baselines.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from data_models import (DEVICE, HAVE_MAMBA, LSTMReg, MambaReg,
                                  make_series, windowize)
from ckb_dynamic import DynamicCKBSeqLoss
from robust_baselines import HuberSeqLoss, TukeyBiweightSeqLoss

LOSSES = ["mse", "huber_static", "tukey_static", "ckb_dynamic_seq"]
CONTAMS = [0.0, 0.01, 0.05, 0.10, 0.20]
SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60


def make_crit(loss_name, n_train):
    if loss_name == "mse":
        return torch.nn.MSELoss(), False
    if loss_name == "huber_static":
        return HuberSeqLoss(beta=0.98, k=1.345), False
    if loss_name == "tukey_static":
        return TukeyBiweightSeqLoss(beta=0.98, c=4.685), False
    if loss_name == "ckb_dynamic_seq":
        return DynamicCKBSeqLoss(n_train=n_train, beta=0.98, p_min_frac=0.2,
                                  c_base=21.95, k_decay=0.95), True
    raise ValueError(loss_name)


def run_one(model_ctor, loss_name, Xtr, Ytr, Xte, Yte, seed, epochs=EPOCHS, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = model_ctor().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, device=DEVICE)
    Ytr_t = torch.tensor(Ytr, device=DEVICE)
    Xte_t = torch.tensor(Xte, device=DEVICE)
    Yte_t = torch.tensor(Yte, device=DEVICE)

    crit, needs_idx = make_crit(loss_name, Xtr_t.shape[0])
    n = Xtr_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            yhat = model(Xtr_t[idx])
            loss = crit(yhat, Ytr_t[idx], idx.cpu()) if needs_idx else crit(yhat, Ytr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        mse_te = float(torch.mean((Yte_t - model(Xte_t)) ** 2))
    return mse_te


def experiment(model_ctor, model_name, contam, seeds=SEEDS):
    x, y = make_series(n=6000, contam_frac=0.0, seed=1)
    Xall, Yall = windowize(x, y, seq_len=30)
    n_train = int(len(Xall) * 0.7)
    Xte, Yte = Xall[n_train:], Yall[n_train:]

    per_seed = {loss: [] for loss in LOSSES}
    for seed in seeds:
        x_tr_raw, y_tr_raw = make_series(n=int(6000 * 0.75), contam_frac=contam, seed=0)
        Xtr, Ytr = windowize(x_tr_raw, y_tr_raw, seq_len=30)
        mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
        Xtr_n = (Xtr - mu) / sigma
        Ytr_n = (Ytr - mu) / sigma
        Xte_n = (Xte - mu) / sigma
        Yte_n = (Yte - mu) / sigma
        for loss_name in LOSSES:
            mse_te = run_one(model_ctor, loss_name, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed)
            per_seed[loss_name].append(mse_te)
    return per_seed


def db_gain(base, vals):
    return float(np.mean(10 * np.log10(np.array(base)) - 10 * np.log10(np.array(vals))))


if __name__ == "__main__":
    print(f"device: {DEVICE} | mamba_ssm: {HAVE_MAMBA} | {len(SEEDS)} seeds, {EPOCHS} epochs")
    print(f"contamination: {CONTAMS}, losses: {LOSSES}\n")

    models = [("LSTM", LSTMReg)]
    if HAVE_MAMBA:
        models.append(("Mamba", MambaReg))

    all_out = {}
    for model_name, ctor in models:
        all_out[model_name] = {}
        for contam in CONTAMS:
            print(f"\n{'='*70}\n{model_name} | contamination={contam*100:.0f}%\n{'='*70}")
            per_seed = experiment(ctor, model_name, contam)
            base = per_seed["mse"]
            row = {}
            for loss_name in LOSSES:
                g = db_gain(base, per_seed[loss_name])
                row[loss_name] = {"per_seed_mse": per_seed[loss_name], "db_gain_vs_mse": g}
                print(f"  {loss_name:<18} dB-gain-vs-MSE={g:+.3f}")

            sig = {}
            dyn = np.array(per_seed["ckb_dynamic_seq"])
            for rival in ["mse", "huber_static", "tukey_static"]:
                riv = np.array(per_seed[rival])
                try:
                    stat, p = wilcoxon(riv, dyn, alternative="greater")
                except ValueError as e:
                    stat, p = float("nan"), float("nan")
                    print(f"  [warning] Wilcoxon test failed ({rival}): {e}")
                sig[f"ckb_dynamic_vs_{rival}"] = {"statistic": float(stat), "p_value": float(p)}
                print(f"  Wilcoxon dyn vs {rival}: stat={stat:.3f} p={p:.4g}")

            all_out[model_name][contam] = {"results": row, "wilcoxon": sig}

    out_path = Path(__file__).resolve().parent.parent / "results" / "lstm_mamba_baselines.json"
    out_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
