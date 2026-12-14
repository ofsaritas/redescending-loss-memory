# -*- coding: utf-8 -*-
"""Counter-decay sensitivity and memoryless weight on the LSTM (Table 3).

lambda = 0 gives k_i = 1{z^2 > 1}, i.e. a memoryless weight (w_soft below the
threshold, 0 above it) with all other components unchanged. lambda = 0.95 is the
default and reproduces A_baseline of lstm_ablation.py. Data, split, seeds and
training are identical to lstm_ablation.py.
Output: results/lstm_lambda_memoryless.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from data_models import make_series, windowize
from ckb_dynamic import DynamicCKBSeqLoss
from lstm_ablation import SEEDS, run_one

LAMBDAS = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
CONTAMS = [0.10, 0.20]
OUT = Path(__file__).resolve().parent.parent / "results" / "lstm_lambda_memoryless.json"

if __name__ == "__main__":
    out = {}
    for contam in CONTAMS:
        x, y = make_series(n=6000, contam_frac=0.0, seed=1)
        Xall, Yall = windowize(x, y, seq_len=30)
        n_train = int(len(Xall) * 0.7)
        Xte, Yte = Xall[n_train:], Yall[n_train:]
        per_seed = {str(l): [] for l in LAMBDAS}
        for seed in SEEDS:
            x_tr_raw, y_tr_raw = make_series(n=int(6000 * 0.75), contam_frac=contam, seed=0)
            Xtr, Ytr = windowize(x_tr_raw, y_tr_raw, seq_len=30)
            mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
            Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma
            Xte_n = (Xte - mu) / sigma; Yte_n = (Yte - mu) / sigma
            for lam in LAMBDAS:
                ctor = lambda n, lam=lam: DynamicCKBSeqLoss(
                    n_train=n, beta=0.98, p_min_frac=0.2, c_base=21.95, k_decay=lam,
                    adaptive_c=True, scale_estimator="multi_p")
                per_seed[str(lam)].append(run_one(ctor, Xtr_n, Ytr_n, Xte_n, Yte_n, seed=seed))
            print(f"contam={contam} seed={seed} " +
                  " ".join(f"{l}:{per_seed[str(l)][-1]:.5f}" for l in LAMBDAS), flush=True)
        means = {k: float(np.mean(v)) for k, v in per_seed.items()}
        stds = {k: float(np.std(v, ddof=1)) for k, v in per_seed.items()}
        # one-sided: does lambda = 0.95 give lower error than lambda = 0?
        p_mem = float(wilcoxon(per_seed["0.95"], per_seed["0.0"], alternative="less").pvalue)
        out[str(contam)] = {"per_seed_mse": per_seed, "means": means, "std": stds,
                            "wilcoxon_mem095_lt_mem0": p_mem}
        print(contam, means, "p=", p_mem, flush=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("results written to", OUT)
    sys.exit(0)
