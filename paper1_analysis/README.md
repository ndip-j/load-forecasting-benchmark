# Paper 1: post-training analysis

`analyze.py` reads the saved predictions in `../paper1_final_results/predictions/` and writes the tables in `outputs/`:

- seed-level summaries (mean and SD over three training seeds) for each recurrent configuration;
- peak-demand (training-period P90 and P95 load) and high-ramp (P90 absolute one-hour change) metrics;
- paired circular moving-block bootstrap comparisons (2,000 replicates; 24-hour blocks, with 48- and 168-hour sensitivity), computed on the seed-averaged hourly predictions.

Requires `numpy` and `pandas`. Run from this folder: `python analyze.py`.
