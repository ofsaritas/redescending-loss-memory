# -*- coding: utf-8 -*-
"""Running residual scores for detecting persistently contaminated examples (Section 3.5).

The model is trained with plain MSE on the mixed-noise series, and the residual
of every training example is stored after each epoch. Candidate scores:

  k_flag_ema_<lambda>  EMA of the binary flag 1{z^2 > 1}
  z2_ema_<lambda>      EMA of the continuous z^2
  mean_sq_resid        mean e^2 over all epochs
  mean_z2              mean z^2 over all epochs
  final_resid          e^2 at the final epoch (memoryless)
  final_z2             z^2 at the final epoch

ROC-AUC is computed as in k_detector_auroc.py.
Output: results/detector_continuous_score_comparison.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data_models import DEVICE, LSTMReg, MambaReg, HAVE_MAMBA  # noqa: E402
from mixed_noise_experiment import (CONTAM_FRAC, SEQ_LEN, make_series_mixed,  # noqa: E402
                                     windowize_mixed)
from ckb_dynamic import multi_p  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
BS = 128
C_BASE = 21.95


def train_and_track(model_ctor, Xtr, Ytr, seed, epochs=EPOCHS, lr=1e-3, bs=BS):
    """Train with MSE and return the (n_train, epochs) matrix of signed training residuals."""
    torch.manual_seed(seed)
    model = model_ctor().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, device=DEVICE)
    Ytr_t = torch.tensor(Ytr, device=DEVICE)
    n = Xtr_t.shape[0]
    crit = torch.nn.MSELoss()

    resid_history = np.zeros((n, epochs), dtype=np.float32)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        model.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            yhat = model(Xtr_t[idx])
            loss = crit(yhat, Ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            e = (Ytr_t - model(Xtr_t)).cpu().numpy()
        resid_history[:, ep] = e
    return resid_history


def scores_from_history(resid_history, k_decays=(0.90, 0.95, 0.99)):
    """Compute the candidate scores; the scale p is re-estimated with multi_p at every epoch."""
    n, epochs = resid_history.shape
    sq_resid_history = resid_history ** 2
    z2_hist = np.zeros_like(sq_resid_history)
    for ep in range(epochs):
        e = resid_history[:, ep]
        p_hat = max(multi_p(e), 1e-12)
        z2_hist[:, ep] = sq_resid_history[:, ep] / (C_BASE * p_hat)

    scores = {}
    for kd in k_decays:
        k = np.zeros(n, dtype=np.float64)
        flag = (z2_hist > 1.0).astype(np.float64)
        for ep in range(epochs):
            k = kd * k + (1 - kd) * flag[:, ep]
        scores[f"k_flag_ema_{kd}"] = k.copy()

    # continuous EMAs with the same decays
    for kd in k_decays:
        k = np.zeros(n, dtype=np.float64)
        for ep in range(epochs):
            k = kd * k + (1 - kd) * z2_hist[:, ep]
        scores[f"z2_ema_{kd}"] = k.copy()

    scores["mean_sq_resid"] = sq_resid_history.mean(axis=1)
    scores["mean_z2"] = z2_hist.mean(axis=1)
    scores["final_resid"] = sq_resid_history[:, -1]
    scores["final_z2"] = z2_hist[:, -1]
    return scores


def experiment(model_name, model_ctor, seeds=SEEDS):
    print(f"\n{'='*70}\n{model_name} | detector score comparison\n{'='*70}")
    all_scores_auroc_all = {}
    all_scores_auroc_hetero = {}
    for seed in seeds:
        x_tr, y_tr, hetero_tr, contam_tr = make_series_mixed(n=int(6000 * 0.75),
                                                              contam_frac=CONTAM_FRAC, seed=0)
        Xtr, Ytr, Htr, Ctr = windowize_mixed(x_tr, y_tr, hetero_tr, contam_tr, seq_len=SEQ_LEN)
        mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
        Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma

        hist = train_and_track(model_ctor, Xtr_n, Ytr_n, seed=seed)
        scores = scores_from_history(hist)

        y_true_all = Ctr.astype(int)
        mask_subset = Ctr | (Htr & ~Ctr)
        y_true_sub = Ctr[mask_subset].astype(int)

        for name, sc in scores.items():
            auc_all = roc_auc_score(y_true_all, sc)
            auc_hetero = roc_auc_score(y_true_sub, sc[mask_subset])
            all_scores_auroc_all.setdefault(name, []).append(auc_all)
            all_scores_auroc_hetero.setdefault(name, []).append(auc_hetero)
        print(f"  seed={seed} done")

    print(f"\n  --- {model_name}: AUROC of each score, mean over seeds ---")
    print(f"  {'Score':<20}{'vs all':>12}{'vs hetero_clean':>28}")
    rows = {}
    for name in all_scores_auroc_all:
        a1 = float(np.mean(all_scores_auroc_all[name]))
        a2 = float(np.mean(all_scores_auroc_hetero[name]))
        rows[name] = {"auroc_vs_all": a1, "auroc_vs_hetero_only": a2}
        print(f"  {name:<20}{a1:>12.4f}{a2:>28.4f}")

    best = max(rows.items(), key=lambda kv: kv[1]["auroc_vs_all"])
    print(f"\n  best score (AUROC vs all): {best[0]} = {best[1]['auroc_vs_all']:.4f}")
    return rows


if __name__ == "__main__":
    print(f"device: {DEVICE} | mamba_ssm: {HAVE_MAMBA}")
    out = {"LSTM": experiment("LSTM", LSTMReg)}
    if HAVE_MAMBA:
        out["Mamba"] = experiment("Mamba", MambaReg)
    out_path = ROOT.parent / "results" / "detector_continuous_score_comparison.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
