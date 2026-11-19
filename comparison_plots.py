"""Publication-friendly accuracy plots from the validated comparison table."""

import os
from pathlib import Path
import tempfile

# Use a writable font cache and a non-interactive backend for script execution.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "river_stage_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_STYLES = {
    "persistence": ("Persistence", "#666666", "o"),
    "sarima": ("SARIMA", "#D55E00", "s"),
    "lstm": ("LSTM", "#0072B2", "^"),
    "timesfm": ("TimesFM", "#009E73", "D"),
}
STATION_LABELS = {"humaita": "Humaitá", "manicore": "Manicoré", "porto_velho": "Porto Velho"}


def generate_comparison_plots(summary, destination, *, dpi=300, formats=("png", "svg"),
                              stage_unit="input units"):
    """Plot each scope separately; do not pool stations or ensemble LSTM seeds.

    Metric bands show between-seed standard deviation. Skill bands show paired
    temporal block-bootstrap confidence intervals, as recorded in the CSV.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    stations = list(summary["station"].drop_duplicates())
    metrics = {
        "mae": ("MAE", f"MAE ({stage_unit})", "Lower is better"),
        "rmse": ("RMSE", f"RMSE ({stage_unit})", "Lower is better"),
        "bias": ("Bias", f"Bias ({stage_unit})", "Predicted minus observed; zero is ideal"),
        "r2": ("R²", "R²", "Higher is better; maximum = 1"),
        "mae_skill": ("MAE skill against persistence", "MAE improvement (%)", "Positive values improve on persistence"),
    }
    files = []
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
             "axes.spines.top": False, "axes.spines.right": False,
             "svg.fonttype": "none", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        for scope in ("point", "trajectory"):
            subset = summary[summary["scope"] == scope]
            if subset.empty:
                continue
            scope_label = "Exact forecast day" if scope == "point" else "Trajectory from day 1 to horizon"
            for metric, (title, ylabel, guidance) in metrics.items():
                fig, axes = plt.subplots(1, len(stations), figsize=(4.7 * len(stations), 5.2),
                                         sharey=True, squeeze=False)
                handles, labels = {}, {}
                try:
                    for ax, station in zip(axes[0], stations):
                        for model, (label, color, marker) in MODEL_STYLES.items():
                            rows = subset[(subset["station"] == station) & (subset["model"] == model)].sort_values("horizon")
                            if rows.empty:
                                continue
                            x = rows["horizon"].to_numpy()
                            scale = 100 if metric == "mae_skill" else 1
                            y = rows[f"{metric}_mean"].to_numpy() * scale
                            line, = ax.plot(x, y, label=label, color=color, marker=marker,
                                            linewidth=1.8, markersize=5)
                            handles[model], labels[model] = line, label
                            if metric == "mae_skill":
                                low = rows["mae_skill_ci_low"].to_numpy() * scale
                                high = rows["mae_skill_ci_high"].to_numpy() * scale
                            else:
                                deviation = rows[f"{metric}_seed_std"].to_numpy()
                                low, high = y - deviation, y + deviation
                                if metric in ("mae", "rmse"):
                                    low = np.maximum(0, low)
                            ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
                        ax.set_title(STATION_LABELS.get(station, station.replace("_", " ").title()))
                        ax.set_xlabel("Forecast horizon (days)")
                        ax.set_xticks(sorted(subset["horizon"].unique()))
                        ax.grid(axis="y", alpha=0.22)
                        ax.set_axisbelow(True)
                        if metric in ("bias", "mae_skill"):
                            ax.axhline(0, color="#333333", linewidth=0.9, linestyle="--", zorder=0)
                    if metric in ("mae", "rmse"):
                        axes[0, 0].set_ylim(bottom=0)
                    axes[0, 0].set_ylabel(ylabel)
                    fig.suptitle(f"{title} | {scope_label}", fontsize=15, y=0.97)
                    fig.text(0.5, 0.905, guidance, ha="center", fontsize=10, color="#555555")
                    fig.legend(list(handles.values()), list(labels.values()), loc="lower center",
                               bbox_to_anchor=(0.5, 0.075), ncol=4, frameon=False)
                    note = ("Shading: approximate 95% paired block-bootstrap intervals; no multiple-comparison adjustment."
                            if metric == "mae_skill" else
                            "Lines: mean of per-seed metrics. Shading: ±1 seed standard deviation (LSTM); not a confidence interval.")
                    fig.text(0.5, 0.025, note, ha="center", fontsize=8.5, color="#555555")
                    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.24, wspace=0.16)
                    for extension in formats:
                        path = destination / f"{scope}_{metric}_by_horizon.{extension}"
                        fig.savefig(path, dpi=dpi, bbox_inches="tight")
                        files.append(path)
                finally:
                    plt.close(fig)
    return files
