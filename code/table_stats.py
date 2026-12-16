"""Summary statistics of Tables 2 and 3 and the multiple-comparison test of Section 3.4.

Reads only the stored per-seed results in ../results, so no training run is needed.
  Table 2   mean and standard deviation (n - 1) of the per-seed dB gain over MSE,
            one-sided paired Wilcoxon tests of the dynamic mixture against Huber and Tukey
  Table 3   mean and standard deviation (n - 1) of the per-seed test MSE (x 1e-3),
            one-sided Wilcoxon test of lambda = 0.95 against the memoryless weight (lambda = 0)
  Sec. 3.4  24 one-sided Wilcoxon tests in the combined series and their Holm-Bonferroni adjustment
Output: ../results/table_stats.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parent.parent / "results"
load = lambda name: json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731

STATIC = ("huber_static", "tukey_static")
LOSSES = STATIC + ("ckb_dynamic_seq",)


def db_gain(base, x):
    """Per-seed gain over MSE in dB."""
    return 10 * np.log10(np.asarray(base)) - 10 * np.log10(np.asarray(x))


def holm(p):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def table2():
    main = load("lstm_mamba_baselines")
    out = {}
    for model, rates in main.items():
        out[model] = {}
        for rate, block in rates.items():
            r = block["results"]
            row = {}
            for k in LOSSES:
                g = db_gain(r["mse"]["per_seed_mse"], r[k]["per_seed_mse"])
                row[k] = {"mean_db": float(g.mean()), "sd_db": float(g.std(ddof=1))}
            for k in STATIC:
                p = wilcoxon(r[k]["per_seed_mse"], r["ckb_dynamic_seq"]["per_seed_mse"], alternative="greater").pvalue
                row[f"p_dynamic_vs_{k}"] = float(p)
            out[model][rate] = row
    return out


def table3():
    abl, lam = load("lstm_ablation"), load("lstm_lambda_memoryless")
    out = {}
    for rate in ("0.1", "0.2"):
        rows = {}
        for k, v in abl[rate]["per_seed_mse"].items():
            x = np.asarray(v) * 1e3
            rows[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}
        for k, v in lam[rate]["per_seed_mse"].items():
            x = np.asarray(v) * 1e3
            rows[f"lambda_{k}"] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}
        p = wilcoxon(lam[rate]["per_seed_mse"]["0.95"], lam[rate]["per_seed_mse"]["0.0"], alternative="less").pvalue
        rows["p_lambda095_lt_lambda0"] = float(p)
        out[rate] = rows
    return out


def section34():
    mix = load("mixed_noise_experiment")
    tests = []
    for model in ("LSTM", "Mamba"):
        ps = mix[model]["per_seed"]
        for dyn in ("ckb_dynamic_seq", "dyn_huber_tukey"):
            for riv in STATIC:
                for reg in ("mse_all", "mse_normal", "mse_hetero"):
                    p = wilcoxon(ps[dyn][reg], ps[riv][reg], alternative="less").pvalue
                    tests.append({"model": model, "dynamic": dyn, "static": riv, "region": reg, "p": float(p)})
    adj = holm([t["p"] for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = float(a)
    return {"n_tests": len(tests), "n_p_below_0.05": sum(t["p"] < 0.05 for t in tests),
            "min_p_holm": float(adj.min()), "tests": tests}


if __name__ == "__main__":
    out = {"table2": table2(), "table3": table3(), "section3_4": section34()}
    (RES / "table_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for model, rates in out["table2"].items():
        for rate, row in rates.items():
            cells = "  ".join(f"{row[k]['mean_db']:+.2f} ± {row[k]['sd_db']:.2f}" for k in LOSSES)
            print(f"Table 2  {model:5s} {float(rate) * 100:3.0f}%  {cells}  "
                  f"p = {row['p_dynamic_vs_huber_static']:.3f} / {row['p_dynamic_vs_tukey_static']:.3f}")
    for rate, rows in out["table3"].items():
        print(f"Table 3  {float(rate) * 100:.0f}%  " + "  ".join(
            f"{k} {v['mean']:.2f} ± {v['sd']:.2f}" for k, v in rows.items() if isinstance(v, dict)))
    s = out["section3_4"]
    print(f"Section 3.4  {s['n_tests']} tests, {s['n_p_below_0.05']} with p < 0.05, "
          f"smallest Holm-adjusted p = {s['min_p_holm']:.2f}")
