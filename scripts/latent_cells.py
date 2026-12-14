"""Repeat the representation analysis with infected cells counted (S4).

Distinguish no free virions at the readout from extinction, which also
requires the absence of infected cells awaiting lysis.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq

from src.models.viral_growth import G_eq_all_steps
from scripts.sim_check_hill_estimator import simulate_free_virions

C, TL, B, DT = 4.8, 0.25, 10, 1.0
A_VALUES = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}
POOL = 2_000_000
BATCH = 500_000


def simulate(A, rng):
    free, latent = [], []
    for _ in range(POOL // BATCH):
        f, l = simulate_free_virions(BATCH, A, C, TL, B, DT, rng)
        free.append(f)
        latent.append(l)
    return np.concatenate(free), np.concatenate(latent)


def run(seed=20261107):
    rng = np.random.default_rng(seed)

    rows = []
    pools = {}
    for label, A in A_VALUES.items():
        free, latent = simulate(A, rng)
        pools[label] = (free, latent)

        no_free = free == 0
        hidden = no_free & (latent > 0)
        true_ext = no_free & (latent == 0)
        G0 = float(G_eq_all_steps(x=0.0, t=DT, A=A, C=C, TL=TL, B=B))

        rows.append({
            "A_label": label, "A": A,
            "G0_analytic": G0,
            "P_no_free": float(no_free.mean()),
            "P_no_free_with_latent": float(hidden.mean()),
            "P_true_extinct": float(true_ext.mean()),
            "share_of_extinct_with_latent": float(hidden.sum() / no_free.sum()),
            "baseline_published": 1.0 - G0,
            "baseline_wider": 1.0 - float(true_ext.mean()),
        })
    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(summary.round(5).to_string(index=False))

    # Per-animal D-hat under the wider definition, at the median A.
    free, latent = pools["Median"]
    represented = (free > 0) | (latent > 0)

    def survival_wider(D):
        """A lineage is represented if a filtered free virion survives, or a burst pends."""
        kept = rng.binomial(free, D) > 0
        return float((kept | (latent > 0)).mean())

    D_df = pd.read_csv("results/recipient_D_hat.csv")
    D_df = D_df[D_df["category"] == "filter_needed"]
    ceiling = float(represented.mean())
    floor = float((latent > 0).mean())
    print(f"\nwider-definition ceiling at the median A: {ceiling:.4f} "
          f"(published {1.0 - float(G_eq_all_steps(x=0.0, t=DT, A=A_VALUES['Median'], C=C, TL=TL, B=B)):.4f})")
    print(f"wider-definition floor at D -> 0 (latent cells alone): {floor:.4f}")

    out = []
    for r in D_df.itertuples():
        if r.p_obs >= ceiling:
            D_wider, note = np.nan, "above ceiling"
        elif r.p_obs <= floor:
            D_wider, note = np.nan, "below latent floor"
        else:
            D_wider, note = brentq(lambda D: survival_wider(D) - r.p_obs,
                                   1e-9, 1.0, xtol=1e-6), ""
        out.append({"gp": int(r.gp), "p_obs": r.p_obs, "D_published": r.D_Median,
                    "D_wider": D_wider, "note": note,
                    "ratio": D_wider / r.D_Median if D_wider == D_wider else np.nan})
    per_animal = pd.DataFrame(out)
    print(per_animal.round(5).to_string(index=False))
    print(f"\nmedian D: published {per_animal.D_published.median():.5f}, "
          f"wider {per_animal.D_wider.median():.5f}")

    Path("results").mkdir(exist_ok=True)
    summary.to_csv("results/latent_cells_summary.csv", index=False)
    per_animal.to_csv("results/latent_cells_per_animal.csv", index=False)
    print("wrote results/latent_cells_summary.csv and results/latent_cells_per_animal.csv")


if __name__ == "__main__":
    run()
