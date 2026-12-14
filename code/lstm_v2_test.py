# -*- coding: utf-8 -*-
"""Dynamic Huber-Tukey mixture against static Huber and Tukey (Section 3.3).

Same protocol as lstm_ablation.py: 10 and 20% contamination, five seeds.
Output: results/lstm_mamba_v3_huber_tukey.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from data_models import DEVICE, LSTMReg, MambaReg, HAVE_MAMBA, make_series, windowize
from ckb_dynamic import DynamicHuberTukeyLoss
from robust_baselines import HuberSeqLoss, TukeyBiweightSeqLoss

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
CONTAMS = [0.10, 0.20]


def run_one(model_ctor, loss_ctor, needs_idx, Xtr, Ytr, Xte, Yte, seed, epochs=EPOCHS, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = model_ctor().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, device=DEVICE); Ytr_t = torch.tensor(Ytr, device=DEVICE)
    Xte_t = torch.tensor(Xte, device=DEVICE); Yte_t = torch.tensor(Yte, device=DEVICE)
    crit = loss_ctor(Xtr_t.shape[0])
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
        return float(torch.mean((Yte_t - model(Xte_t)) ** 2))


LOSSES = {
    "mse": (lambda n: torch.nn.MSELoss(), False),
    "huber_static": (lambda n: HuberSeqLoss(beta=0.98, k=1.345), False),
    "tukey_static": (lambda n: TukeyBiweightSeqLoss(beta=0.98, c=4.685), False),
    "dyn_huber_tukey": (lambda n: DynamicHuberTukeyLoss(n_train=n, beta=0.98, p_min_frac=0.2,
                                                         c_base=21.95, k_decay=0.95,
                                                         adaptive_c=True, scale_estimator="mad"), True),
}


def wrap_no_idx(ctor):
    def f(n):
        inner = ctor(n)
        def g(yhat, y, idx=None):
            return inner(yhat, y)
        return g
    return f


def run_model(model_name, model_ctor):
    out = {}
    for contam in CONTAMS:
        print(f"\n{'='*70}\n{model_name} | Huber-Tukey mixture | contamination={contam*100:.0f}%\n{'='*70}")
        x, y = make_series(n=6000, contam_frac=0.0, seed=1)
        Xall, Yall = windowize(x, y, seq_len=30)
        n_train = int(len(Xall) * 0.7)
        Xte, Yte = Xall[n_train:], Yall[n_train:]

        per_seed = {name: [] for name in LOSSES}
        for seed in SEEDS:
            x_tr_raw, y_tr_raw = make_series(n=int(6000 * 0.75), contam_frac=contam, seed=0)
            Xtr, Ytr = windowize(x_tr_raw, y_tr_raw, seq_len=30)
            mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
            Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma
            Xte_n = (Xte - mu) / sigma; Yte_n = (Yte - mu) / sigma
            for name, (ctor, needs_idx) in LOSSES.items():
                c2 = ctor if needs_idx else wrap_no_idx(ctor)
                mse_te = run_one(model_ctor, c2, needs_idx, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed)
                per_seed[name].append(mse_te)
            print(f"  seed={seed} done")

        base = np.array(per_seed["mse"])
        means_db = {}
        for name in LOSSES:
            vals = np.array(per_seed[name])
            means_db[name] = float(np.mean(10*np.log10(base) - 10*np.log10(vals)))
            print(f"  {name:<16} mean-mse={vals.mean():.5f} dB-gain-vs-mse={means_db[name]:+.3f}")

        sig = {}
        dyn = np.array(per_seed["dyn_huber_tukey"])
        for rival in ["mse", "huber_static", "tukey_static"]:
            riv = np.array(per_seed[rival])
            stat, p = wilcoxon(riv, dyn, alternative="greater")
            sig[rival] = {"statistic": float(stat), "p_value": float(p)}
            print(f"  Wilcoxon dyn_huber_tukey vs {rival}: p={p:.4g}")

        out[contam] = {"per_seed_mse": per_seed, "db_gain": means_db, "wilcoxon": sig}
    return out


if __name__ == "__main__":
    print(f"device: {DEVICE} | mamba_ssm: {HAVE_MAMBA}")
    all_out = {"LSTM": run_model("LSTM", LSTMReg)}
    if HAVE_MAMBA:
        all_out["Mamba"] = run_model("Mamba", MambaReg)
    out_path = Path(__file__).resolve().parent.parent / "results" / "lstm_mamba_v3_huber_tukey.json"
    out_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
