# Recurrent networks versus gradient boosting for one-hour-ahead load forecasting

Code, results and trained models for the paper *Recurrent networks versus gradient boosting for one-hour-ahead load forecasting: a controlled benchmark with an input-availability audit* by Deborah Jegede (Nile University of Nigeria), submitted to *Electric Power Systems Research*.

## Data

The study uses the public **Smart Grid Load Forecasting Dataset (5-Year Hourly)**, released on Kaggle under the MIT License. It is not copied here. Download `smartgrid_5yr_hourly_natural.csv` and place it in the repository root, next to `split_indices.npz`.

| File | SHA-256 |
| --- | --- |
| `smartgrid_5yr_hourly_natural.csv` | `3b159b6d13b5953835a87f932bc5242caec61cc235dfe40c2f6a725416a2a648` |
| `split_indices.npz` | `d6f9651a07fcc68b058f1d12572e6dc07025835173ef052785ae28f957a76dca` |

Chronological split (row indices of the 43,848-row file): training targets 168–30,699, validation 30,700–39,464, test 39,465–43,847 (2 July – 31 December 2024, 4,383 hours).

## Layout

```
paper1_notebooks/        Feature pipeline and model training notebooks
paper1_final_results/
  predictions/           Test-period predictions for every model and seed (plus LightGBM validation predictions)
  *.keras, *.joblib      Trained LSTM/GRU models (3 seeds each) and LightGBM models
  *_history.csv          Training histories
  *.csv                  Metrics, peak/ramp results and block-bootstrap comparisons
  manifest.json          Dataset and split hashes, settings and software versions
  make_figures.py        Script for the paper's figures
  figures_final/         Figures as submitted
paper1_analysis/         Seed summaries, peak/ramp summaries and bootstrap diagnostics (analyze.py)
```

## How to reproduce

1. Create a Python 3.10 environment and install `requirements.txt`.
2. Place the dataset CSV and `split_indices.npz` in the repository root.
3. Run the notebooks in `paper1_notebooks/` in order.
4. Run `python paper1_analysis/analyze.py` and `python paper1_final_results/make_figures.py`.

Results were produced on CPU only. Neural-network results may differ slightly across hardware and library versions even with fixed seeds.

## Licence

MIT License (see `LICENSE`). The dataset remains under its own licence.
