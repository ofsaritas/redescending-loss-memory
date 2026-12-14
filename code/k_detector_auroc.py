# -*- coding: utf-8 -*-
"""Detection of persistently contaminated examples by the final counter value k_i (Section 3.5).

The dynamic losses are trained on the mixed-noise series of
mixed_noise_experiment.py and the final k_i is used as a score. ROC-AUC is
computed for contaminated against all other examples, and for contaminated
against heteroskedastic-clean examples only.
Output: results/k_detector_auroc.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from data_models import DEVICE, LSTMReg, MambaReg, HAVE_MAMBA
from ckb_dynamic import DynamicCKBSeqLoss, DynamicHuberTukeyLoss
from mixed_noise_experiment import (CONTAM_FRAC, SEQ_LEN, make_series_mixed,
                                     windowize_mixed)

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
LOSS_CTORS = {
    "ckb_dynamic_seq": lambda n: DynamicCKBSeqLoss(n_train=n, beta=0.98, p_min_frac=0.2,
                                                     c_base=21.95, k_decay=0.95),
    "dyn_huber_tukey": lambda n: DynamicHuberTukeyLoss(n_train=n, beta=0.98, p_min_frac=0.2,
                                                        c_base=21.95, k_decay=0.95,
                                                        adaptive_c=True, scale_estimator="mad"),
}


def train_get_k(model_ctor, loss_ctor, Xtr, Ytr, seed, epochs=EPOCHS, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = model_ctor().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, device=DEVICE); Ytr_t = torch.tensor(Ytr, device=DEVICE)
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
    return crit.k.clone().numpy()


def experiment(model_name, model_ctor, seeds=SEEDS):
    print(f"\n{'='*70}\n{model_name} | AUROC of k_i\n{'='*70}")
    results = {name: {"auroc_vs_all": [], "auroc_vs_hetero_only": []} for name in LOSS_CTORS}
    for seed in seeds:
        x_tr, y_tr, hetero_tr, contam_tr = make_series_mixed(n=int(6000 * 0.75),
                                                              contam_frac=CONTAM_FRAC, seed=0)
        Xtr, Ytr, Htr, Ctr = windowize_mixed(x_tr, y_tr, hetero_tr, contam_tr, seq_len=SEQ_LEN)
        mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
        Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma

        for name, ctor in LOSS_CTORS.items():
            k_final = train_get_k(model_ctor, ctor, Xtr_n, Ytr_n, seed=seed)
            # contaminated vs all other examples
            y_true_all = Ctr.astype(int)
            auroc_all = roc_auc_score(y_true_all, k_final)
            # contaminated vs heteroskedastic-clean examples only
            mask_subset = Ctr | (Htr & ~Ctr)
            y_true_sub = Ctr[mask_subset].astype(int)
            auroc_hetero = roc_auc_score(y_true_sub, k_final[mask_subset])
            results[name]["auroc_vs_all"].append(auroc_all)
            results[name]["auroc_vs_hetero_only"].append(auroc_hetero)
        print(f"  seed={seed} done")

    print(f"\n  --- {model_name}: AUROC of k_i, mean over seeds ---")
    for name, d in results.items():
        a1 = np.mean(d["auroc_vs_all"]); a2 = np.mean(d["auroc_vs_hetero_only"])
        print(f"  {name:<18} AUROC(vs all)={a1:.4f}  AUROC(vs hetero_clean)={a2:.4f}")
    return results


if __name__ == "__main__":
    print(f"device: {DEVICE} | mamba_ssm: {HAVE_MAMBA}")
    out = {"LSTM": experiment("LSTM", LSTMReg)}
    if HAVE_MAMBA:
        out["Mamba"] = experiment("Mamba", MambaReg)
    out_path = Path(__file__).resolve().parent.parent / "results" / "k_detector_auroc.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
