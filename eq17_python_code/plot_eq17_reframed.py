"""Draw manuscript Figure 3 from the calculated two-day curves."""

from pathlib import Path
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / "eq17_values.csv"
OUTPUT_STEM = HERE / "results" / "eq17_vs_lambda_D_reframed"
PATHS = ("A", "B", "C", "T_L")
FILTER_VALUES = (1.0, 0.1, 0.01, 0.001)


def main():
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(float(row["time_days"]) != 2.0 for row in rows):
        raise ValueError("The saved curves must all use the two-day readout.")

    curves = {}
    used_rows = 0
    for path in PATHS:
        for d in FILTER_VALUES:
            selected = sorted(
                (row for row in rows
                 if row["parameter"] == path and float(row["D_hat"]) == d),
                key=lambda row: float(row["reduction_pct"]),
            )
            if not selected:
                raise ValueError(f"No saved curve for {path} and D={d}.")
            x = [float(row["reduction_pct"]) for row in selected]
            y = [float(row["representation"]) for row in selected]
            if len(x) != len(set(x)):
                raise ValueError(f"Repeated growth settings for {path} and D={d}.")
            if any(not math.isfinite(value) or value < 0 or value > 1 for value in y):
                raise ValueError("The saved representation values must lie in [0,1].")
            curves[path, d] = (x, y)
            used_rows += len(selected)
    if used_rows != len(rows):
        raise ValueError("The table contains rows outside the plotted scenario design.")

    marker_rows = [row for row in rows
                   if row["parameter"] == "T_L"
                   and math.isclose(float(row["T_L_days"]), 0.5, abs_tol=1e-12)]
    if not marker_rows:
        raise ValueError("The saved table lacks the 12-hour eclipse marker.")
    marker = float(marker_rows[0]["reduction_pct"])
    if any(not math.isclose(float(row["reduction_pct"]), marker, abs_tol=1e-10)
           for row in marker_rows):
        raise ValueError("The saved eclipse markers disagree.")

    colors = ["#0072B2", "#D55E00", "#009E73", "#7B3294"]
    styles = ["-", (0, (5, 2.2)), "-.", (0, (1.2, 1.5))]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.12, top=0.875,
                        wspace=0.15, hspace=0.22)
    ymax = max(max(values[1]) for values in curves.values())
    for panel, (ax, path) in enumerate(zip(axes.flat, PATHS)):
        for j, d in enumerate(FILTER_VALUES):
            x, y = curves[path, d]
            ax.plot(x, y, color=colors[j], linestyle=styles[j], linewidth=2.5)
        if path == "T_L":
            ax.axvline(marker, color="#888888", linestyle=(0, (3, 3)),
                       linewidth=1.0, zorder=0)
        ax.set(xlim=(0, 100), ylim=(0, 1.12 * ymax))
        ax.set_xticks(range(0, 101, 20))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", color="#D6DCE2", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(0.96, 0.93, rf"({chr(97+panel)})  ${path}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=17)
    handles = [Line2D([0], [0], color=colors[j], linestyle=styles[j],
                      linewidth=2.5, label=rf"$D={d:g}$")
               for j, d in enumerate(FILTER_VALUES)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.975),
               ncol=len(FILTER_VALUES), frameon=False, columnspacing=2.8,
               handlelength=3.2, fontsize=16)
    fig.supxlabel(r"Reduction in growth rate $\lambda$ (%)", y=0.035, fontsize=18)
    fig.supylabel(r"Lineage representation $1-G(1-D,2)$", x=0.025, fontsize=18)
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_STEM.with_suffix(".pdf")
    fig.savefig(target, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved {target} from {used_rows} rows")
    print(f"12-hour eclipse marker {marker:.12f} percent growth reduction.")


if __name__ == "__main__":
    main()
