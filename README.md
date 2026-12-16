# Per-example self-calibration of redescending losses in LSTM and Mamba models

Code and per-seed results for the article *Testing per-example self-calibration of redescending losses in
recurrent and state-space sequence models* (Ö. F. Sarıtaş, Kayseri Üniversitesi Mühendislik ve Fen Bilimleri
Dergisi).

## Contents

| Path | Purpose | Output (`results/`) | Article |
|---|---|---|---|
| `code/data_models.py` | Synthetic series, windowing, LSTM and Mamba regressors | – | Section 2.5 |
| `code/ckb_dynamic.py` | Dynamic mixture loss (`DynamicCKBSeqLoss`) and Huber/Tukey mixture (`DynamicHuberTukeyLoss`) | – | Sections 2.1–2.3, 3.3 |
| `code/robust_baselines.py` | Static Huber and Tukey losses with running MAD scale | – | Section 2.5 |
| `code/lstm_mamba_baselines.py` | Main contamination sweep (MSE, Huber, Tukey, dynamic) | `lstm_mamba_baselines.json` | Table 2, Figure 1 |
| `code/lstm_ablation.py` | Ablation of adaptive threshold and scale estimator (LSTM) | `lstm_ablation.json` | Table 3 |
| `code/lstm_lambda_memoryless.py` | Counter-decay sensitivity and memoryless weight, λ = 0 (LSTM) | `lstm_lambda_memoryless.json` | Table 3 |
| `code/lstm_v2_test.py` | Mixture rebuilt from Huber and Tukey shapes | `lstm_mamba_v3_huber_tukey.json` | Table 4 |
| `code/mixed_noise_experiment.py` | Combined persistent + heteroskedastic series | `mixed_noise_experiment.json` | Table 5, Figure 2 |
| `code/k_detector_auroc.py` | AUC of the loss counter as a detector | `k_detector_auroc.json` | Table 6 |
| `code/detector_continuous_score.py` | MSE-trained detector-only run (binary, EMA and final-epoch scores) | `detector_continuous_score_comparison.json` | Table 6 |
| `code/table_stats.py` | Means, standard deviations and Wilcoxon tests of Tables 2–3, the 24 tests of Section 3.4 and their Holm–Bonferroni adjustment, all from the stored JSON files | `table_stats.json` | Tables 2–3, Section 3.4 |
| `code/make_figures.py` | Figures 1 and 2 from the JSON files | `figures/` | Figures 1–2 |

The experiment files store the per-seed test MSE of every method, so all means, standard deviations, dB gains and
Wilcoxon tests in the article can be recomputed from them. `table_stats.py` does this for Tables 2–3 and Section 3.4.
The exception is `detector_continuous_score_comparison.json`, which stores the AUC of each score averaged over the
five seeds, as reported in Table 6, and not the per-seed values.

## Requirements

Python 3.11, PyTorch 2.5 (CUDA), NumPy 2.4, SciPy 1.17, scikit-learn 1.9, Matplotlib 3.11. The Mamba runs
additionally need the `mamba-ssm` package with its CUDA kernel (Linux or WSL); without it the scripts run the
LSTM part only.

## Running

```
cd code
python lstm_mamba_baselines.py
python lstm_ablation.py
python lstm_lambda_memoryless.py
python lstm_v2_test.py
python mixed_noise_experiment.py
python k_detector_auroc.py
python detector_continuous_score.py
python table_stats.py
python make_figures.py
```

`table_stats.py` needs no GPU and runs in a few seconds.

Seeds 0–4 are fixed in the scripts. The training series and its contamination pattern are fixed, and the seed
changes only the weight initialisation and the minibatch order. GPU non-determinism can change the last digits.
