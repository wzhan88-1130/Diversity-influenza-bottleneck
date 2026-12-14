"""Draw viral load and effective diversity by donor-recipient pair (Fig. S4)."""

import re
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data/pbio.3003352.s007.xlsx")

TITER_C = "#1f3c88"     # viral load
HILL_C = "#c1440e"      # diversity


def load():
    m = pd.read_excel(DATA, sheet_name="SupFig_1B")
    roles = (m[["experiment", "pair", "animal.number", "type", "cage"]]
             .drop_duplicates()
             .pivot_table(index=["experiment", "pair", "cage"],
                          columns="type", values="animal.number",
                          aggfunc="first").reset_index()
             .rename(columns={"Inoculated": "donor", "Exposed": "recipient"}))

    div = pd.read_excel(DATA, sheet_name="SupFig_3ABC")
    rows = []
    for _, r in div.iterrows():
        g = re.match(r"^E(\d+)-GP(\d+)-D(\d+)$", str(r.sampleID))
        if g is None:
            continue
        rows.append({"experiment": int(g.group(1)), "gp": int(g.group(2)),
                     "day": int(g.group(3)),
                     "hill": float(np.exp(r.shannon_mean))})
    return m, roles, pd.DataFrame(rows)


def run():
    m, roles, div = load()
    rec = pd.read_csv("results/recipient_L1_L2.csv").set_index("gp")

    n = len(roles)
    ncol, nrow = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.3 * nrow),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, (_, pr) in zip(axes, roles.iterrows()):
        d, r = int(pr.donor), int(pr.recipient)
        ax2 = ax.twinx()

        for gp, ls, lbl in [(d, "-", "donor"), (r, "--", "recipient")]:
            t = m[m["animal.number"] == gp].sort_values("dpi")
            ax.plot(t.dpi, t.titer, ls, color=TITER_C, lw=1.3,
                    marker="o", ms=2.5, label=f"{lbl} titer")
            h = div[div.gp == gp].sort_values("day")
            if len(h):
                ax2.plot(h.day, h.hill, ls, color=HILL_C, lw=1.1,
                         marker="s", ms=2.5, alpha=0.85)

        if r in rec.index:
            for day in (rec.loc[r, "t1_dpi"], rec.loc[r, "t2_dpi"]):
                ax.axvline(day, color="0.75", lw=0.8, zorder=0)

        ax2.set_yscale("log")
        ax2.set_ylim(1, 3000)
        ax.set_ylim(1, 9.5)
        ax.set_title(f"GP{d:02d} → GP{r:02d}   E{int(pr.experiment)}, "
                     f"{pr.cage}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax2.tick_params(labelsize=6, colors=HILL_C)
        ax.tick_params(axis="y", colors=TITER_C)
        ax.grid(alpha=0.2, lw=0.4)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.supxlabel("day post inoculation of the donor", fontsize=9)
    fig.text(0.005, 0.5, "log$_{10}$ titer (PFU/mL)", rotation=90,
             va="center", color=TITER_C, fontsize=9)
    fig.text(0.988, 0.5, "effective lineages $e^{H}$", rotation=-90,
             va="center", ha="left", color=HILL_C, fontsize=9)
    fig.suptitle("Solid: donor.  Dashed: recipient.  Vertical lines mark the "
                 "two days used for the contraction ratio.", fontsize=8.5,
                 y=0.998)
    fig.tight_layout(rect=[0.018, 0.012, 0.972, 0.985])

    dest = Path("results/figures")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "per_animal_timelines.png"
    fig.savefig(out, dpi=170)
    print(f"wrote {out}  ({n} pairs)")

    miss = [int(p.recipient) for _, p in roles.iterrows()
            if not len(div[div.gp == int(p.recipient)])]
    if miss:
        print("recipients with no diversity data:", miss)


if __name__ == "__main__":
    run()
