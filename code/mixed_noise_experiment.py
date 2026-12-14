# -*- coding: utf-8 -*-
"""Mixed persistent contamination and transient heteroskedastic noise (Section 3.5, Figure 2).

The series has the same AR(2) and sinusoidal structure as data_models.make_series,
but in a fixed fraction of every period the noise standard deviation is
multiplied by HETERO_MULT. This pattern depends only on time, so training and
test series share it. Student-t shocks are added only to training targets
outside the heteroskedastic segments. The test series is not contaminated.

Test error is reported for the whole series and separately for the normal and
heteroskedastic segments. Final-epoch counter values k_i are reported for
contaminated, heteroskedastic-clean and normal-clean training examples.
Output: results/mixed_noise_experiment.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from data_models import DEVICE, LSTMReg, MambaReg, HAVE_MAMBA
from ckb_dynamic import DynamicCKBSeqLoss, DynamicHuberTukeyLoss
from robust_baselines import HuberSeqLoss, TukeyBiweightSeqLoss

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
SEQ_LEN = 30
HETERO_MULT = 6.0
HETERO_PERIOD = 100
HETERO_WIDTH = 0.30
CONTAM_FRAC = 0.15  # fraction of non-heteroskedastic points that are contaminated


def make_series_mixed(n=6000, contam_frac=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    phase = (t % HETERO_PERIOD) / HETERO_PERIOD
    is_hetero = phase < HETERO_WIDTH  # depends on time only, not on the seed

    x = np.zeros(n)
    base_std = 0.05
    for i in range(2, n):
        local_std = base_std * (HETERO_MULT if is_hetero[i] else 1.0)
        x[i] = (0.6 * x[i - 1] - 0.2 * x[i - 2]
                + 0.5 * np.sin(2 * np.pi * i / 50) + 0.3 * np.sin(2 * np.pi * i / 17)
                + local_std * rng.standard_normal())
    y = x.copy()
    contam_mask = np.zeros(n, dtype=bool)
    if contam_frac > 0:
        candidates = np.where(~is_hetero)[0]
        rmask = rng.random(len(candidates)) < contam_frac
        bad_idx = candidates[rmask]
        contam_mask[bad_idx] = True
        imp = rng.standard_t(df=2, size=n) * y.std() * 1.5
        y[contam_mask] += imp[contam_mask]
    return x.astype(np.float32), y.astype(np.float32), is_hetero, contam_mask


def windowize_mixed(x, y, is_hetero, contam_mask, seq_len=SEQ_LEN):
    Xs, Ys, Hs, Cs = [], [], [], []
    for i in range(len(x) - seq_len):
        Xs.append(x[i:i + seq_len])
        Ys.append(y[i + seq_len])
        Hs.append(is_hetero[i + seq_len])
        Cs.append(contam_mask[i + seq_len])
    return (np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32),
            np.array(Hs, dtype=bool), np.array(Cs, dtype=bool))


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
    if loss_name == "dyn_huber_tukey":
        return DynamicHuberTukeyLoss(n_train=n_train, beta=0.98, p_min_frac=0.2,
                                      c_base=21.95, k_decay=0.95,
                                      adaptive_c=True, scale_estimator="mad"), True
    raise ValueError(loss_name)


LOSSES = ["mse", "huber_static", "tukey_static", "ckb_dynamic_seq", "dyn_huber_tukey"]


def run_one(model_ctor, loss_name, Xtr, Ytr, Xte, Yte, Hte, seed, epochs=EPOCHS, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = model_ctor().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, device=DEVICE); Ytr_t = torch.tensor(Ytr, device=DEVICE)
    Xte_t = torch.tensor(Xte, device=DEVICE); Yte_t = torch.tensor(Yte, device=DEVICE)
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
        pred = model(Xte_t)
        err = (Yte_t - pred) ** 2
        mse_all = float(err.mean())
        mse_hetero = float(err[torch.tensor(Hte, device=DEVICE)].mean())
        mse_normal = float(err[torch.tensor(~Hte, device=DEVICE)].mean())

    k_final = None
    if needs_idx:
        k_final = crit.k.clone().numpy()
    return {"mse_all": mse_all, "mse_hetero": mse_hetero, "mse_normal": mse_normal, "k_final": k_final}


def experiment(model_name, model_ctor, seeds=SEEDS):
    print(f"\n{'='*70}\n{model_name} | mixed heteroskedastic noise and persistent contamination\n{'='*70}")
    x_te, y_te, hetero_te, _ = make_series_mixed(n=6000, contam_frac=0.0, seed=1)
    Xall, Yall, Hall, _ = windowize_mixed(x_te, y_te, hetero_te, np.zeros_like(hetero_te))
    n_train_split = int(len(Xall) * 0.7)
    Xte, Yte, Hte = Xall[n_train_split:], Yall[n_train_split:], Hall[n_train_split:]

    per_seed = {loss: {"mse_all": [], "mse_hetero": [], "mse_normal": []} for loss in LOSSES}
    k_diag = {"ckb_dynamic_seq": {"contam": [], "hetero_clean": [], "normal_clean": []},
              "dyn_huber_tukey": {"contam": [], "hetero_clean": [], "normal_clean": []}}

    for seed in seeds:
        x_tr, y_tr, hetero_tr, contam_tr = make_series_mixed(n=int(6000 * 0.75),
                                                              contam_frac=CONTAM_FRAC, seed=0)
        Xtr, Ytr, Htr, Ctr = windowize_mixed(x_tr, y_tr, hetero_tr, contam_tr)
        mu, sigma = Xtr.mean(), Xtr.std() + 1e-8
        Xtr_n = (Xtr - mu) / sigma; Ytr_n = (Ytr - mu) / sigma
        Xte_n = (Xte - mu) / sigma; Yte_n = (Yte - mu) / sigma

        print(f"  seed={seed}  (train hetero-frac={Htr.mean():.3f}, contam-frac={Ctr.mean():.3f})")
        for loss_name in LOSSES:
            r = run_one(model_ctor, loss_name, Xtr_n, Ytr_n, Xte_n, Yte_n, Hte, seed=seed)
            for k in ("mse_all", "mse_hetero", "mse_normal"):
                per_seed[loss_name][k].append(r[k])
            if r["k_final"] is not None and loss_name in k_diag:
                kf = r["k_final"]
                k_diag[loss_name]["contam"].append(float(kf[Ctr].mean()) if Ctr.any() else float("nan"))
                hetero_clean = Htr & ~Ctr
                k_diag[loss_name]["hetero_clean"].append(float(kf[hetero_clean].mean()))
                normal_clean = ~Htr & ~Ctr
                k_diag[loss_name]["normal_clean"].append(float(kf[normal_clean].mean()))

    base_all = np.array(per_seed["mse"]["mse_all"])
    base_hetero = np.array(per_seed["mse"]["mse_hetero"])
    base_normal = np.array(per_seed["mse"]["mse_normal"])
    summary = {}
    print(f"\n  --- {model_name}: dB gain over MSE by segment ---")
    print(f"  {'Loss':<18}{'All':>10}{'Normal':>14}{'Heteroskedastic':>18}")
    for loss_name in LOSSES:
        vals_all = np.array(per_seed[loss_name]["mse_all"])
        vals_h = np.array(per_seed[loss_name]["mse_hetero"])
        vals_n = np.array(per_seed[loss_name]["mse_normal"])
        g_all = float(np.mean(10*np.log10(base_all) - 10*np.log10(vals_all)))
        g_h = float(np.mean(10*np.log10(base_hetero) - 10*np.log10(vals_h)))
        g_n = float(np.mean(10*np.log10(base_normal) - 10*np.log10(vals_n)))
        summary[loss_name] = {"gain_all": g_all, "gain_hetero": g_h, "gain_normal": g_n}
        print(f"  {loss_name:<18}{g_all:>+10.3f}{g_n:>+14.3f}{g_h:>+18.3f}")

    print(f"\n  --- mean final-epoch k_i by example group ---")
    for loss_name, d in k_diag.items():
        c_m = np.nanmean(d["contam"]); h_m = np.nanmean(d["hetero_clean"]); n_m = np.nanmean(d["normal_clean"])
        print(f"  {loss_name:<18} contaminated={c_m:.3f}  hetero_clean={h_m:.3f}  normal_clean={n_m:.3f}")

    # one-sided Wilcoxon tests in each segment
    sig = {}
    for region, key in [("all", "mse_all"), ("normal", "mse_normal"), ("hetero", "mse_hetero")]:
        dyn = np.array(per_seed["dyn_huber_tukey"][key])
        for rival in ["tukey_static", "huber_static", "ckb_dynamic_seq"]:
            riv = np.array(per_seed[rival][key])
            try:
                stat, p = wilcoxon(riv, dyn, alternative="greater")
            except ValueError:
                stat, p = float("nan"), float("nan")
            sig[f"{region}__dyn_huber_tukey_vs_{rival}"] = {"statistic": float(stat), "p_value": float(p)}
    print("\n  One-sided Wilcoxon (dyn_huber_tukey better), by segment:")
    for k, v in sig.items():
        print(f"    {k:<45} p={v['p_value']:.4g}")

    return {"per_seed": per_seed, "summary": summary, "k_diag": k_diag, "wilcoxon": sig}


if __name__ == "__main__":
    print(f"device: {DEVICE} | mamba_ssm: {HAVE_MAMBA}")
    print(f"hetero_mult={HETERO_MULT} hetero_period={HETERO_PERIOD} hetero_width={HETERO_WIDTH} "
          f"contam_frac={CONTAM_FRAC} | {len(SEEDS)} seeds, {EPOCHS} epochs\n")

    out = {"LSTM": experiment("LSTM", LSTMReg)}
    if HAVE_MAMBA:
        out["Mamba"] = experiment("Mamba", MambaReg)

    out_path = Path(__file__).resolve().parent.parent / "results" / "mixed_noise_experiment.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nresults written to {out_path}")
