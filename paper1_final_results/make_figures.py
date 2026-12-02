# ============================================================
# PAPER 1 — FINAL PUBLICATION FIGURES
#
# Uses FINAL PRIMARY rain-free results only.
# No model training.
#
# Expected location:
#   paper1_final_results/
#       make_figures.py
#       primary_overall_summary.csv
#       primary_peak_summary.csv
#       primary_ramp_summary.csv
#       predictions/
#
# Outputs:
#   figures_final/
#       Figure1_Overall_RMSE.png/.pdf
#       Figure2_Configuration_Analysis.png/.pdf
#       Figure3_Operating_Conditions.png/.pdf
#       Figure4_Seven_Day_Forecast.png/.pdf
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 0. PATHS
# ============================================================

# Script is expected to sit inside paper1_final_results.
OUT = Path(__file__).resolve().parent

PRED_DIR = OUT / "predictions"
FIG_DIR = OUT / "figures_final"
FIG_DIR.mkdir(exist_ok=True)

OVERALL_FILE = OUT / "primary_overall_summary.csv"
PEAK_FILE = OUT / "primary_peak_summary.csv"
RAMP_FILE = OUT / "primary_ramp_summary.csv"


# ============================================================
# 1. CHECK REQUIRED FILES
# ============================================================

required_files = [
    OVERALL_FILE,
    PEAK_FILE,
    RAMP_FILE,
]

for f in required_files:
    if not f.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{f}"
        )

if not PRED_DIR.exists():
    raise FileNotFoundError(
        f"Prediction folder not found:\n{PRED_DIR}"
    )


# ============================================================
# 2. LOAD FINAL RESULT TABLES
# ============================================================

overall = pd.read_csv(OVERALL_FILE)
peak = pd.read_csv(PEAK_FILE)
ramp = pd.read_csv(RAMP_FILE)


required_overall_cols = {
    "Model",
    "RMSE_mean",
    "RMSE_SD",
}

required_condition_cols = {
    "Condition",
    "Model",
    "RMSE_mean",
    "RMSE_SD",
}

if not required_overall_cols.issubset(overall.columns):
    raise ValueError(
        "primary_overall_summary.csv does not contain "
        "the expected columns."
    )

if not required_condition_cols.issubset(peak.columns):
    raise ValueError(
        "primary_peak_summary.csv does not contain "
        "the expected columns."
    )

if not required_condition_cols.issubset(ramp.columns):
    raise ValueError(
        "primary_ramp_summary.csv does not contain "
        "the expected columns."
    )


# ============================================================
# 3. MODEL LABELS
# ============================================================

LABELS = {
    "E_no_rain": "Exogenous-only LSTM",
    "H24": "Load-only LSTM",
    "H24W": "Lag-augmented LSTM",
    "HC": "Calendar-context LSTM",
    "F_no_rain": "Full LSTM",
    "GRU_F_no_rain": "Full GRU",
    "Ridge_corrected_no_rain": "Ridge",
    "LightGBM_no_rain": "LightGBM",
    "Persistence": "Persistence",
    "Seasonal_24h": "Seasonal 24 h",
    "Seasonal_168h": "Seasonal 168 h",
}


# ============================================================
# 4. COMMON HELPERS
# ============================================================

def save_figure(fig, stem):
    """
    Save publication figure as:
      - 300-dpi PNG
      - vector PDF
    """

    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    print(f"Saved: {png_path.name}")
    print(f"Saved: {pdf_path.name}")


def get_overall(model):
    row = overall.loc[
        overall["Model"] == model
    ]

    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one overall row for {model}, "
            f"found {len(row)}."
        )

    return row.iloc[0]


def get_condition(data, model, condition):
    row = data.loc[
        (data["Model"] == model)
        & (data["Condition"] == condition)
    ]

    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one row for "
            f"{model} / {condition}, found {len(row)}."
        )

    return row.iloc[0]


def load_prediction(filename):
    path = PRED_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file missing:\n{path}"
        )

    p = pd.read_csv(path)

    expected = {
        "row",
        "timestamp",
        "actual_kw",
        "predicted_kw",
    }

    if not expected.issubset(p.columns):
        raise ValueError(
            f"{filename} has unexpected columns:\n"
            f"{list(p.columns)}"
        )

    p["timestamp"] = pd.to_datetime(
        p["timestamp"]
    )

    return p


# ============================================================
# FIGURE 1
# OVERALL RMSE OF LEARNED MODELS BELOW PERSISTENCE
#
# Reference results that would distort the plotting scale are
# stated below the plot rather than plotted as bars.
# ============================================================

fig1_models = [
    "LightGBM_no_rain",
    "GRU_F_no_rain",
    "F_no_rain",
    "HC",
    "H24W",
    "H24",
    "Ridge_corrected_no_rain",
]

fig1_rows = []

for model in fig1_models:
    row = get_overall(model)

    fig1_rows.append({
        "Model": model,
        "Label": LABELS[model],
        "RMSE": row["RMSE_mean"],
        "SD": row["RMSE_SD"],
    })

fig1_df = pd.DataFrame(fig1_rows)

# Sort from lowest to highest RMSE.
fig1_df = fig1_df.sort_values(
    "RMSE",
    ascending=True
).reset_index(drop=True)


fig, ax = plt.subplots(
    figsize=(8.5, 5.6)
)

y = np.arange(len(fig1_df))

bars = ax.barh(y, fig1_df["RMSE"])
has_sd = fig1_df["SD"].notna().to_numpy()
ax.errorbar(fig1_df["RMSE"][has_sd], y[has_sd], xerr=fig1_df["SD"][has_sd],
            fmt="none", ecolor="black", capsize=4)
ax.set_xlim(0, (fig1_df["RMSE"] + fig1_df["SD"].fillna(0)).max() * 1.12)

ax.set_yticks(y)
ax.set_yticklabels(fig1_df["Label"])

ax.invert_yaxis()

ax.set_xlabel("RMSE (kW)")
ax.set_ylabel("")

#ax.set_title(
#    "Overall forecasting performance on the held-out test set"
#)

ax.grid(
    axis="x",
    alpha=0.25
)

# Numeric labels at ends of bars.
for bar, value, sd in zip(bars, fig1_df["RMSE"], fig1_df["SD"].fillna(0)):
    ax.text(value + sd + 60, bar.get_y() + bar.get_height()/2,
            f"{value:,.0f}", va="center", fontsize=9)

# Reference results deliberately not plotted as bars.
reference_models = [
    "E_no_rain",
    "Persistence",
    "Seasonal_168h",
    "Seasonal_24h",
]

reference_text = []

for model in reference_models:
    row = get_overall(model)

    reference_text.append(
        f"{LABELS[model]}: "
        f"{row['RMSE_mean']:,.0f} kW"
    )

#fig.text(
#    0.5,
#    -0.03,
#    "Reference RMSE values not plotted to preserve the "
#    "scale of the learned-model comparison:\n"
#    + "   |   ".join(reference_text),
#    ha="center",
#    va="top",
#    fontsize=8.5
#)

fig.tight_layout()

save_figure(
    fig,
    "Figure1_Overall_RMSE"
)

plt.close(fig)


# ============================================================
# FIGURE 2
# INCREMENTAL LSTM CONFIGURATIONS + GRU ARCHITECTURE COMPARISON
#
# Individual seed points are reconstructed from
# primary_overall_runs.csv.
# ============================================================

RUNS_FILE = OUT / "primary_overall_runs.csv"

if not RUNS_FILE.exists():
    raise FileNotFoundError(
        f"Required file not found:\n{RUNS_FILE}"
    )

runs = pd.read_csv(RUNS_FILE)

required_run_cols = {
    "Model",
    "Seed",
    "RMSE",
}

if not required_run_cols.issubset(runs.columns):
    raise ValueError(
        "primary_overall_runs.csv does not contain "
        "Model, Seed and RMSE."
    )


feature_models = [
    "H24",
    "H24W",
    "HC",
    "F_no_rain",
]

architecture_model = "GRU_F_no_rain"

# Gap before GRU intentionally separates the architecture change.
x_positions = {
    "H24": 0,
    "H24W": 1,
    "HC": 2,
    "F_no_rain": 3,
    "GRU_F_no_rain": 4.5,
}


fig, ax = plt.subplots(
    figsize=(9, 5.6)
)

all_models_fig2 = (
    feature_models
    + [architecture_model]
)

for model in all_models_fig2:

    model_runs = runs.loc[
        runs["Model"] == model,
        "RMSE"
    ].dropna()

    if len(model_runs) != 3:
        raise ValueError(
            f"{model}: expected 3 neural runs, "
            f"found {len(model_runs)}."
        )

    x = x_positions[model]

    # Individual seed observations.
    ax.scatter(np.full(len(model_runs), x), model_runs, s=45, zorder=3,
            color="0.6", label="Individual seeds" if model == "H24" else None)
    
    # Mean ± SD.
    mean_rmse = model_runs.mean()
    sd_rmse = model_runs.std(ddof=1)

    ax.errorbar(x, mean_rmse, yerr=sd_rmse, fmt="D", markersize=7, capsize=5,
                    linewidth=1.5, zorder=4, color="black",
                    label="Mean ± SD" if model == "H24" else None)

# Connect only the FEATURE progression.
feature_means = [
    runs.loc[
        runs["Model"] == model,
        "RMSE"
    ].mean()
    for model in feature_models
]

feature_x = [
    x_positions[m]
    for m in feature_models
]

ax.plot(
    feature_x,
    feature_means,color="black", linestyle=":",
    linewidth=1.2,
    alpha=0.7
)


# Architecture divider.
divider_x = 3.75

ax.axvline(
    divider_x,
    linestyle="--",
    linewidth=1,
    alpha=0.6
)

lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.12 * (hi - lo))

ax.text(
    3.37,
    ax.get_ylim()[1],
    "Input/configuration progression",
    ha="right",
    va="top",
    fontsize=9
)

ax.text(
    4.12,
    ax.get_ylim()[1],
    "Architecture\ncomparison",
    ha="left",
    va="top",
    fontsize=9
)


ax.set_xticks(
    [
        x_positions[m]
        for m in all_models_fig2
    ]
)

ax.set_xticklabels(
    [
        LABELS[m]
        for m in all_models_fig2
    ],
    rotation=15,
    ha="right"
)

ax.set_ylabel("RMSE (kW)")
ax.set_xlabel("")

#ax.set_title(
#    "Configuration and recurrent-architecture comparison"
#)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.legend(frameon=False, loc="lower left")

fig.tight_layout()

save_figure(
    fig,
    "Figure2_Configuration_Analysis"
)

plt.close(fig)


# ============================================================
# FIGURE 3
# PERFORMANCE UNDER OPERATING CONDITIONS
#
# Inclusion rule:
#   all learned primary models except E-no-rain.
#
# Conditions:
#   Overall
#   P90
#   P95
#   High-ramp P90
# ============================================================

fig3_models = [
    "H24",
    "H24W",
    "HC",
    "F_no_rain",
    "GRU_F_no_rain",
    "Ridge_corrected_no_rain",
    "LightGBM_no_rain",
]

conditions = [
    "Overall",
    "P90",
    "P95",
    "High-ramp P90",
]

condition_labels = {
    "Overall": "Overall",
    "P90": "Peak P90",
    "P95": "Peak P95",
    "High-ramp P90": "High-ramp P90",
}


fig3_rows = []

for model in fig3_models:

    # Overall
    row = get_overall(model)

    fig3_rows.append({
        "Model": model,
        "Condition": "Overall",
        "RMSE": row["RMSE_mean"],
        "SD": row["RMSE_SD"],
    })

    # Peaks
    for condition in ["P90", "P95"]:

        row = get_condition(
            peak,
            model,
            condition
        )

        fig3_rows.append({
            "Model": model,
            "Condition": condition,
            "RMSE": row["RMSE_mean"],
            "SD": row["RMSE_SD"],
        })

    # Ramp
    row = get_condition(
        ramp,
        model,
        "High-ramp P90"
    )

    fig3_rows.append({
        "Model": model,
        "Condition": "High-ramp P90",
        "RMSE": row["RMSE_mean"],
        "SD": row["RMSE_SD"],
    })


fig3_df = pd.DataFrame(fig3_rows)


fig, ax = plt.subplots(
    figsize=(11, 6.2)
)

x = np.arange(len(conditions))

width = 0.11

offsets = (
    np.arange(len(fig3_models))
    - (len(fig3_models) - 1) / 2
) * width


for offset, model in zip(
    offsets,
    fig3_models
):

    subset = (
        fig3_df[
            fig3_df["Model"] == model
        ]
        .set_index("Condition")
        .loc[conditions]
    )

    ax.bar(
        x + offset,
        subset["RMSE"],
        width,
        yerr=subset["SD"] if subset["SD"].notna().any() else None,
        capsize=2,
        label=LABELS[model]
    )


ax.set_xticks(x)

ax.set_xticklabels(
    [
        condition_labels[c]
        for c in conditions
    ]
)

ax.set_ylabel("RMSE (kW)")
ax.set_xlabel("")

#ax.set_title(
#    "Forecasting performance across overall, peak and high-ramp conditions"
#)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.legend(
    ncol=2,
    frameon=False,
    fontsize=8.5
)

#fig.text(
#    0.5,
#    -0.015,
#    "P90 and P95 load thresholds and the P90 absolute-ramp "
#    "threshold were derived from the training data. "
#    "Conditional test subsets were identified using observed "
#    "held-out load or observed held-out load changes.",
#    ha="center",
#    va="top",
#    fontsize=8.5
#)

fig.tight_layout()

save_figure(
    fig,
    "Figure3_Operating_Conditions"
)

plt.close(fig)


# ============================================================
# FIGURE 4
# FIRST 168 HOURS OF HELD-OUT TEST PERIOD
#
# F and GRU:
#   average predictions across all 3 seeds.
#
# LightGBM:
#   fixed prediction.
#
# The displayed period is predetermined:
#   first 168 test observations.
# ============================================================

def load_seed_ensemble(prefix):

    files = [
        f"{prefix}_seed42.csv",
        f"{prefix}_seed123.csv",
        f"{prefix}_seed456.csv",
    ]

    frames = [
        load_prediction(f)
        for f in files
    ]

    reference = frames[0]

    for p in frames[1:]:

        if not np.array_equal(
            reference["row"].to_numpy(),
            p["row"].to_numpy()
        ):
            raise ValueError(
                f"Test rows differ among {prefix} seed files."
            )

        if not np.allclose(
            reference["actual_kw"].to_numpy(),
            p["actual_kw"].to_numpy()
        ):
            raise ValueError(
                f"Actual load differs among {prefix} seed files."
            )

    prediction_matrix = np.vstack(
        [
            p["predicted_kw"].to_numpy()
            for p in frames
        ]
    )

    result = reference[
        [
            "row",
            "timestamp",
            "actual_kw"
        ]
    ].copy()

    result["predicted_kw"] = (
        prediction_matrix.mean(axis=0)
    )

    return result


f_pred = load_seed_ensemble(
    "F_no_rain"
)

gru_pred = load_seed_ensemble(
    "GRU_F_no_rain"
)

lgbm_pred = load_prediction(
    "LightGBM_no_rain_seedfixed.csv"
)


# Confirm all three series use identical held-out observations.
if not np.array_equal(
    f_pred["row"].to_numpy(),
    gru_pred["row"].to_numpy()
):
    raise ValueError(
        "F and GRU test rows differ."
    )

if not np.array_equal(
    f_pred["row"].to_numpy(),
    lgbm_pred["row"].to_numpy()
):
    raise ValueError(
        "Neural and LightGBM test rows differ."
    )

if not np.allclose(
    f_pred["actual_kw"].to_numpy(),
    lgbm_pred["actual_kw"].to_numpy()
):
    raise ValueError(
        "Actual load differs between prediction files."
    )


# Predetermined first seven days.
N_TRACE = 168

trace = pd.DataFrame({
    "timestamp":
        f_pred["timestamp"].iloc[:N_TRACE],

    "Actual":
        f_pred["actual_kw"].iloc[:N_TRACE],

    "Full LSTM":
        f_pred["predicted_kw"].iloc[:N_TRACE],

    "Full GRU":
        gru_pred["predicted_kw"].iloc[:N_TRACE],

    "LightGBM":
        lgbm_pred["predicted_kw"].iloc[:N_TRACE],
})


fig, ax = plt.subplots(
    figsize=(12, 5.6)
)

ax.plot(
    trace["timestamp"],
    trace["Actual"],
    label="Actual load",
    color="black",
    linewidth=2.0
)

ax.plot(
    trace["timestamp"],
    trace["Full LSTM"],
    label="Full LSTM (3-seed average)",
    linewidth=1.2
)

ax.plot(
    trace["timestamp"],
    trace["Full GRU"],
    label="Full GRU (3-seed average)",
    linewidth=1.2
)

ax.plot(
    trace["timestamp"],
    trace["LightGBM"],
    label="LightGBM",
    linewidth=1.2
)

ax.set_ylabel("Load (kW)")
ax.set_xlabel("")

start_date = trace["timestamp"].iloc[0]
end_date = trace["timestamp"].iloc[-1]

#ax.set_title(
#    "Forecasts during the first seven days of the held-out test period"
#)

ax.grid(
    alpha=0.20
)

ax.legend(
    frameon=False,
    ncol=2
)

fig.autofmt_xdate()

#fig.text(
#    0.5,
#    -0.015,
#    "Displayed interval: "
#    f"{start_date:%d %b %Y %H:%M} to "
#    f"{end_date:%d %b %Y %H:%M}. "
#    "The first 168 held-out observations were selected in advance, "
#    "not according to forecasting performance. "
#    "LSTM and GRU curves are three-seed average predictions.",
#    ha="center",
#    va="top",
#    fontsize=8.5
#)

fig.tight_layout()

save_figure(
    fig,
    "Figure4_Seven_Day_Forecast"
)

plt.close(fig)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n========================================")
print("FINAL FIGURES COMPLETE")
print("========================================")

print(f"\nOutput folder:\n{FIG_DIR}")

print("\nCreated:")

for path in sorted(FIG_DIR.iterdir()):
    print(" ", path.name)

print(
    "\nAll figures were generated from the saved "
    "primary result/prediction files."
)

print("No models were trained.")