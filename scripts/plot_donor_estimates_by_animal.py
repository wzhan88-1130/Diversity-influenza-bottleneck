"""Draw Figure 1 and export the underlying donor estimates."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPRO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_ROOT))
from src.inference.A_estimation import compute_A_from_lambda  # noqa: E402

B, C, T_L = 10.0, 4.8, 0.25
LAMBDA_LIMIT = np.log(B) / T_L          # positive finite A requires lambda below this

# Chart ink and the first three categorical slots of the reference palette.
# These three validate against each other for all pairs, and each experiment
# also has its own marker shape so identity never depends on color alone.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
EXPERIMENTS = {
    1: ("E1", "#2a78d6", "o"),
    2: ("E2", "#eb6834", "s"),
    3: ("E3", "#1baf7a", "^"),
}


def donor_estimates():
    data = pd.read_excel(REPRO_ROOT / "data" / "pbio.3003352.s007.xlsx",
                         sheet_name="SupFig_1B")
    donors = data[data["type"] == "Inoculated"]
    rows = []
    for animal, sub in donors.groupby("animal.number"):
        v1 = sub.loc[sub["dpi"] == 1, "titer"]
        v2 = sub.loc[sub["dpi"] == 2, "titer"]
        if len(v1) != 1 or len(v2) != 1:
            continue
        lam = float(np.log(10) * (v2.iloc[0] - v1.iloc[0]))
        admissible = B * np.exp(-lam * T_L) > 1.0
        rows.append({
            "animal": int(animal),
            "experiment": int(sub["experiment"].iloc[0]),
            "lambda_per_day": lam,
            "A_per_day": compute_A_from_lambda(lam, B=B, C=C, T_L=T_L) if admissible else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("lambda_per_day").reset_index(drop=True)
    # Guard against a silent change in the source data or the formula.
    check = out.set_index("animal")
    assert len(out) == 24 and out["A_per_day"].notna().sum() == 23
    assert abs(check.loc[3, "lambda_per_day"] - 2.5257) < 5e-4
    assert abs(check.loc[3, "A_per_day"] - 1.6964) < 5e-4
    assert abs(check.loc[24, "lambda_per_day"] - 9.5337) < 5e-4
    return out


def style_axis(ax, n_rows):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", colors=INK2, labelsize=9.5, length=3, width=0.8, color=AXIS)
    ax.tick_params(axis="y", length=0, labelsize=9.5, colors=INK2)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    for y in range(n_rows):
        ax.axhline(y, color=GRID, linewidth=0.6, zorder=0)
    ax.set_ylim(-0.7, n_rows - 0.3)


def main():
    est = donor_estimates()
    n = len(est)
    y = np.arange(n)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, (ax_l, ax_a) = plt.subplots(
        1, 2, figsize=(7.0, 6.3), sharey=True,
        gridspec_kw={"wspace": 0.07, "left": 0.085, "right": 0.985,
                     "top": 0.905, "bottom": 0.085})

    lam_median = float(est["lambda_per_day"].median())
    a_vals = est["A_per_day"].dropna()
    a_q1, a_med, a_q3 = (float(a_vals.quantile(q)) for q in (0.25, 0.5, 0.75))

    # Reference marks sit behind the data.
    ax_a.axvspan(a_q1, a_q3, color="#eeede8", zorder=0.5, linewidth=0)
    ax_l.axvline(lam_median, color=INK2, linewidth=1.0, zorder=1)
    ax_a.axvline(a_med, color=INK2, linewidth=1.0, zorder=1)
    ax_l.axvline(LAMBDA_LIMIT, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)

    for exp, (label, color, marker) in EXPERIMENTS.items():
        sub = est[est["experiment"] == exp]
        rows = sub.index.to_numpy()
        ok = sub["A_per_day"].notna().to_numpy()
        size = 70 if marker != "^" else 80
        # Donors with an estimate of A are filled. The one without is open.
        ax_l.scatter(sub["lambda_per_day"][ok], rows[ok], s=size, marker=marker,
                     color=color, edgecolor="white", linewidth=1.0, zorder=3)
        ax_l.scatter(sub["lambda_per_day"][~ok], rows[~ok], s=size, marker=marker,
                     facecolor="white", edgecolor=color, linewidth=1.6, zorder=3)
        ax_a.scatter(sub["A_per_day"][ok], rows[ok], s=size, marker=marker,
                     color=color, edgecolor="white", linewidth=1.0, zorder=3)

    style_axis(ax_l, n)
    style_axis(ax_a, n)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels([f"GP{a:02d}" for a in est["animal"]])
    # Start a little left of zero so the smallest values are not clipped.
    ax_l.set_xlim(-0.35, 10.4)
    ax_l.set_xticks(range(0, 11, 2))
    ax_a.set_xlim(-0.35, 11.2)
    ax_a.set_xticks(range(0, 12, 2))
    ax_l.set_xlabel(r"Estimated growth rate $\widehat{\lambda}$ (day$^{-1}$)", color=INK, fontsize=10.5)
    ax_a.set_xlabel(r"Donor-derived infection rate $A$ (day$^{-1}$)", color=INK, fontsize=10.5)

    top = n - 0.3
    ax_l.annotate(f"median {lam_median:.2f}", xy=(lam_median, top), xytext=(3, 3),
                  textcoords="offset points", fontsize=9, color=INK2, va="bottom", ha="left")
    ax_l.annotate(f"limit {LAMBDA_LIMIT:.2f}", xy=(LAMBDA_LIMIT, top),
                  xytext=(-3, 3), textcoords="offset points", fontsize=9, color=INK2,
                  va="bottom", ha="right")
    ax_a.annotate(f"median {a_med:.2f}, quartiles {a_q1:.2f} and {a_q3:.2f}",
                  xy=(11.2, top), xytext=(0, 3), textcoords="offset points",
                  fontsize=9, color=INK2, va="bottom", ha="right")

    # The donor without an estimate of A gets a plain note in its own row.
    for row in est.index[est["A_per_day"].isna()]:
        ax_a.text(0.25, row, "no positive finite $A$ at the reference values",
                  fontsize=9, color=INK2, va="center", ha="left")

    handles = [Line2D([], [], linestyle="none", marker=m, markersize=7.5, markerfacecolor=c,
                      markeredgecolor="white", markeredgewidth=0.8, label=f"Experiment {lab}")
               for lab, c, m in EXPERIMENTS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=3,
               frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.4,
               labelcolor=INK2)

    figure_dir = REPRO_ROOT / "results" / "figures"
    result_dir = REPRO_ROOT / "results"
    figure_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = "donor_estimates_by_animal"
    fig.savefig(figure_dir / f"{stem}.pdf", dpi=300)
    plt.close(fig)

    table = est.sort_values("animal")
    table.to_csv(result_dir / f"{stem}.csv", index=False, float_format="%.6f")
    print(f"donors {n}, with A {int(a_vals.size)}")
    print(f"median lambda {lam_median:.4f}; A quartiles {a_q1:.4f}, {a_med:.4f}, {a_q3:.4f}")
    print(f"limit ln(B)/T_L {LAMBDA_LIMIT:.4f}")
    print("wrote", figure_dir / f"{stem}.pdf")


if __name__ == "__main__":
    main()
