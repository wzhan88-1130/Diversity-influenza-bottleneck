"""Regenerate the supplementary trajectories with a precise outcome label.

Run this script with Python from any working directory. It requires NumPy,
SciPy, and Matplotlib. It uses the canonical method-of-steps solver and the
full-precision infection-rate quartiles already recorded in table1_G02.py.
The original extinction_A_quantiles figure is left unchanged.
"""

from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPRO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_ROOT))
from src.models.viral_growth import G_eq_all_steps


def main():
    figure_dir = REPRO_ROOT / "results" / "figures"
    result_dir = REPRO_ROOT / "results"
    figure_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    # Full-precision values used in notebooks/table1_G02.py.
    infection_rates = {
        "Q1": 1.1373940865613634,
        "Median": 1.6964397112043428,
        "Q3": 2.401361268190292,
    }
    reported_endpoints = np.array([0.841656, 0.754518, 0.672920])
    time = np.linspace(0.0, 2.0, 1201)
    curves = np.column_stack([
        G_eq_all_steps(
            0.0, time, rate, 4.8, 0.25, 10, n_points_per_step=600
        )
        for rate in infection_rates.values()
    ])
    endpoint_errors = np.abs(curves[-1] - reported_endpoints)
    if not np.all(endpoint_errors < 1e-6):
        raise ValueError("Endpoint probabilities do not match the source table.")

    output_stem = "no_free_virions_A_quantiles"
    np.savetxt(
        result_dir / f"{output_stem}.csv",
        np.column_stack([time, curves]),
        delimiter=",",
        header="time_days,G0_Q1,G0_median,G0_Q3",
        comments="",
        fmt="%.16g",
    )
    metadata = {
        "outcome": "Probability of no free virions at time t",
        "solver": "src.models.viral_growth.G_eq_all_steps",
        "n_points_per_step": 600,
        "B": 10,
        "C_per_day": 4.8,
        "T_L_days": 0.25,
        "A_per_day": infection_rates,
        "A_source": "notebooks/table1_G02.py",
        "G_0_2": dict(zip(infection_rates, curves[-1].tolist())),
        "source_table_G_0_2": dict(zip(infection_rates, reported_endpoints.tolist())),
        "maximum_endpoint_error": float(endpoint_errors.max()),
    }
    (result_dir / f"{output_stem}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [r"$Q_1(A)$", r"$\mathrm{Median}(A)$", r"$Q_3(A)$"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for column, label, color in zip(curves.T, labels, colors):
        ax.plot(time, column, label=label, color=color, linewidth=2)
    ax.set_xlabel("Time (days)", fontsize=16)
    ax.set_ylabel("Probability of no free virions", fontsize=16)
    ax.legend(fontsize=16)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(True, alpha=0.3)
    fig.savefig(figure_dir / f"{output_stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    for label, endpoint, error in zip(infection_rates, curves[-1], endpoint_errors):
        print(f"{label} G(0,2) = {endpoint:.12f}, absolute table error = {error:.3g}")


if __name__ == "__main__":
    main()
