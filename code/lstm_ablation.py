# -*- coding: utf-8 -*-
"""Ablation of the dynamic mixture on the LSTM (Table 3).

Variants:
  A_baseline      adaptive threshold, multi_p scale (default)
  B_no_adaptivec  fixed threshold,    multi_p scale
  C_mad_scale     adaptive threshold, MAD scale
  D_no_ac_mad     fixed threshold,    MAD scale

Static Huber and Tukey losses are trained on the same data as references.
Output: results/lstm_ablation.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from data_models import DEVICE, LSTMReg, make_series, windowize
from ckb_dynamic import DynamicCKBSeqLoss
from robust_baselines import HuberSeqLoss, TukeyBiweightSeqLoss

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
CONTAMS = [0.10, 0.20]

VARIANTS = {
    "A_baseline":     dict(adaptive_c=True,  scale_estimator="multi_p"),
    "B_no_adaptivec": dict(adaptive_c=False, scale_estimator="multi_p"),
    "C_mad_scale":    dict(adaptive_c=True,  scale_estimator="mad"),
    "D_no_ac_mad":    dict(adaptive_c=False, scale_estimator="mad"),
}


def run_one(loss_ctor, Xtr, Ytr, Xte, Yte, seed, epochs=EPOCHS, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = LSTMReg().to(DEVICE)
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
            loss = crit(yhat, Ytr_t[idx], idx.cpu())
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return float(torch.mean((Yte_t - model(Xte_t)) ** 2))


def db_gain(base, vals):
    return float(np.mean(10 * np.log10(np.array(base)) - 10 * np.log10(np.array(vals))))


if __name__ == "__main__":
    print(f"device: {DEVICE} | {len(SEEDS)} seeds, {EPOCHS} epochs | variants: {list(VARIANTS)}\n")

    out = {}
    for contam in CONTAMS:
        print(f"\n{'='*70}\nLSTM ablation | contamination={contam*100:.0f}%\n{'='*70}")
        x, y = make_series(n=6000, contam_frac=0.0, seed=1)
        Xall, Yall = windowize(x, y, seq_len=30)
        n_train = int(len(Xall) * 0.7)
        Xte, Yte = Xall[n_train:], Yall[n_train:]

        per_seed = {v: [] for v in VARIANTS}
        per_seed["huber_static"] = []
        per_seed["tukey_static"] = []
        for seed in SEEDS:
            x_tr_raw, y_tr_raw = make_series(n=int(6000 * 0.75), contam_frac=contam, seed=0)
            Xtr, Ytr = windowize(x_tr_raw, y_tr_raw, seq_len=30)
            mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
            Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma
            Xte_n = (Xte - mu) / sigma; Yte_n = (Yte - mu) / sigma

            for vname, kwargs in VARIANTS.items():
                ctor = lambda n_train, kwargs=kwargs: DynamicCKBSeqLoss(
                    n_train=n_train, beta=0.98, p_min_frac=0.2, c_base=21.95,
                    k_decay=0.95, **kwargs)
                mse_te = run_one(ctor, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed)
                per_seed[vname].append(mse_te)

            # the static losses ignore idx
            def wrap(cls, **kw):
                inner = cls(**kw)
                def f(yhat, y_, idx=None):
                    return inner(yhat, y_)
                return f
            h = wrap(HuberSeqLoss, beta=0.98, k=1.345)
            t = wrap(TukeyBiweightSeqLoss, beta=0.98, c=4.685)
            mse_h = run_one(lambda n_train: h, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed)
            mse_t = run_one(lambda n_train: t, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed)
            per_seed["huber_static"].append(mse_h)
            per_seed["tukey_static"].append(mse_t)
            print(f"  seed={seed} done")

        base = per_seed["A_baseline"]
        print(f"\n  --- contamination {contam*100:.0f}%: mean test MSE ---")
        means = {k: float(np.mean(v)) for k, v in per_seed.items()}
        for k, v in means.items():
            print(f"    {k:<16} {v:.5f}")

        sig = {}
        for vname in VARIANTS:
            dyn = np.array(per_seed[vname])
            for rival in ["huber_static", "tukey_static"]:
                riv = np.array(per_seed[rival])
                try:
                    stat, p = wilcoxon(riv, dyn, alternative="greater")
                except ValueError:
                    stat, p = float("nan"), float("nan")
                sig[f"{vname}_vs_{rival}"] = {"statistic": float(stat), "p_value": float(p)}
        print("\n  One-sided Wilcoxon (variant better than baseline):")
        for k, v in sig.items():
            print(f"    {k:<40} p={v['p_value']:.4g}")

        out[contam] = {"per_seed_mse": per_seed, "means": means, "wilcoxon": sig}

    out_path = Path(__file__).resolve().parent.parent / "results" / "lstm_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
