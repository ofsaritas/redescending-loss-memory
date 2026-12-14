# -*- coding: utf-8 -*-
"""Figures 1 and 2 from the JSON results, at print width (17 cm), 8 pt Times New Roman."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(__file__).resolve().parent.parent / "results"
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
CM = 1 / 2.54
COL = {"huber_static": "#c9821e", "tukey_static": "#2e7d32", "ckb_dynamic_seq": "#1f5fbf"}
LAB = {"huber_static": "Huber (static)", "tukey_static": "Tukey (static)", "ckb_dynamic_seq": "Dynamic mixture"}

# Figure 1: contamination sweep
main = json.loads((RES / "lstm_mamba_baselines.json").read_text(encoding="utf-8"))
rates = ["0.0", "0.01", "0.05", "0.1", "0.2"]
fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 5.6 * CM), sharey=True)
for ax, model in zip(axs, ("LSTM", "Mamba")):
    x = [float(r) * 100 for r in rates]
    for k in ("huber_static", "tukey_static", "ckb_dynamic_seq"):
        y = [main[model][r]["results"][k]["db_gain_vs_mse"] for r in rates]
        ax.plot(x, y, "-o", color=COL[k], lw=1.1, ms=3, label=LAB[k])
    ax.set_title(model)
    ax.set_xlabel("Label contamination (%)")
    ax.set_xticks([0, 1, 5, 10, 20])
    ax.grid(alpha=0.3, lw=0.4)
axs[0].set_ylabel("Gain over MSE (dB)")
axs[1].legend(frameon=False, loc="upper left")
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig1_contam_sweep.png", dpi=600)
plt.close(fig)

# Figure 2: final counter values by group
mixed = json.loads((RES / "mixed_noise_experiment.json").read_text(encoding="utf-8"))
groups = [("normal_clean", "Normal"), ("hetero_clean", "Heteroskedastic\n(transient)"), ("contam", "Contaminated\n(persistent)")]
gcol = ["#9e9e9e", "#c9821e", "#c0392b"]
fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 5.2 * CM), sharey=True)
for ax, model in zip(axs, ("LSTM", "Mamba")):
    kd = mixed[model]["k_diag"]["ckb_dynamic_seq"]
    m = [np.mean(kd[g]) for g, _ in groups]
    s = [np.std(kd[g], ddof=1) for g, _ in groups]
    ax.bar(range(3), m, yerr=s, color=gcol, width=0.6, capsize=3, error_kw={"lw": 0.8})
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for _, lab in groups])
    ax.set_title(model)
    ax.grid(axis="y", alpha=0.3, lw=0.4)
axs[0].set_ylabel("Final-epoch mean $k_i$")
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig2_k_mechanism.png", dpi=600)
plt.close(fig)
print("ok")
