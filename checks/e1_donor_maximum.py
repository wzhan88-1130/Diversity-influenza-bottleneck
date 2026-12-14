"""First-day diversity of the E1 recipients against their donors' maxima.

Supplementary Section S7.5 states that each of the six E1 recipients with the
screening label "filter needed" has a first-day effective diversity above the
highest value its paired donor reaches on any sampled day, and gives GP12 as
the clearest case. No other script prints that comparison, so this one does,
for every donor and recipient pair, from the Holmes et al. spreadsheet and
three tables written by earlier steps.

Run from the archive root, after the first three steps of run_all.py, with

    python checks/e1_donor_maximum.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.recipient_diversity import load_diversity_data  # noqa: E402

RESULTS = ROOT / "results"


def main():
    samples = load_diversity_data(ROOT / "data" / "pbio.3003352.s007.xlsx")
    samples["L"] = np.exp(samples["shannon_mean"])
    pairs = pd.read_csv(RESULTS / "per_animal_A_filter.csv")[["experiment", "donor", "recipient"]]
    first = pd.read_csv(RESULTS / "recipient_L1_L2.csv")[["experiment", "gp", "t1_dpi", "L1"]]
    label = pd.read_csv(RESULTS / "recipient_D_hat.csv")[["experiment", "gp", "category"]]

    rows = []
    for pair in pairs.itertuples():
        donor = samples[(samples.experiment == pair.experiment) & (samples.gp == pair.donor)]
        mine = first[(first.experiment == pair.experiment) & (first.gp == pair.recipient)].iloc[0]
        category = label[(label.experiment == pair.experiment) & (label.gp == pair.recipient)].iloc[0].category
        top = donor.loc[donor.L.idxmax()]
        rows.append({
            "experiment": int(pair.experiment),
            "recipient": int(pair.recipient),
            "category": category,
            "first_day": int(mine.t1_dpi),
            "L1": float(mine.L1),
            "donor": int(pair.donor),
            "donor_days_sampled": len(donor),
            "donor_max_L": float(top.L),
            "donor_max_day": int(top.day),
            "L1_above_donor_max": bool(mine.L1 > top.L),
        })
    table = pd.DataFrame(rows).sort_values(["experiment", "recipient"])
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    for experiment, group in table.groupby("experiment"):
        print(f"\nE{experiment}: first-day diversity above the donor's sampled maximum for "
              f"{int(group.L1_above_donor_max.sum())} of {len(group)} recipients")
    chosen = table[(table.experiment == 1) & (table.category == "filter_needed")]
    print(f"\nE1 recipients labelled filter needed: {len(chosen)}, "
          f"first-day diversity {chosen.L1.min():.0f} to {chosen.L1.max():.0f}, "
          f"above the donor's sampled maximum for {int(chosen.L1_above_donor_max.sum())} of them")
    widest = chosen.loc[(chosen.L1 / chosen.donor_max_L).idxmax()]
    print(f"largest ratio: GP{int(widest.recipient):02d} at {widest.L1:.0f} "
          f"against {widest.donor_max_L:.0f} for its donor GP{int(widest.donor):02d}")

    out = RESULTS / "e1_donor_maximum.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"\nwrote results/{out.name}")


if __name__ == "__main__":
    main()
