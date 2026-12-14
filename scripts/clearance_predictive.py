"""
Predictive test: can clearance alone reproduce each animal's contraction?

Earlier versions of this comparison (clearance_vs_filter.py, then
clearance_floor_hill.py) compared each animal's single observed contraction
ratio against a MEAN predicted ratio. That is not an exclusion test. A single
realisation can fall below a mean through stochastic variation alone, and the
smaller an animal's founding population the wider that variation.

Here the comparison is made against a predictive distribution instead.

For each filter-needed recipient, and each clearance rate in the range the
independent kinetic studies support, we simulate a large pool of single-lineage
outcomes at that animal's growth rate, then resample the animal's own number of
founders from the pool many times. That gives the distribution of contraction
ratios the clearance-only model predicts FOR THAT ANIMAL, including the
sampling variation its founder count implies. We then take the clearance rate
most favourable to the clearance-only explanation, the one whose predictive
distribution reaches lowest, and ask whether the observation falls below its
lower tail.

What this still does not include: measurement error in the observed diversity,
and uncertainty in lambda, B and T_L. The exclusions below are therefore
necessary but not sufficient conditions, and are reported as such.

Run from the project root:

    python -m scripts.clearance_predictive
"""

import numpy as np
import pandas as pd
from pathlib import Path

from scripts.sim_check_hill_estimator import simulate_free_virions, hill1
from scripts.sim_check_A_recovery import TL_FIX, B_FIX

C_RANGE = np.array([2.4, 3.6, 4.8, 6.0, 7.2])   # per day, from the cited studies
POOL = 60_000        # single-lineage outcomes simulated per (lambda, C)
DRAWS = 3_000        # resamples of the animal's founder count
DT = 1.0


def A_for(lam, C, TL=TL_FIX, B=B_FIX):
    denom = B * np.exp(-lam * TL) - 1.0
    return (lam + C) / denom if denom > 0 else np.nan


def predictive(lam, C, n_founders, rng):
    """Distribution of the measurable contraction ratio under no filter."""
    A = A_for(lam, C)
    if not np.isfinite(A) or A <= 0:
        return None
    pool, _ = simulate_free_virions(POOL, A, C, TL_FIX, B_FIX, DT, rng)
    n = max(int(round(n_founders)), 1)
    idx = rng.integers(0, POOL, size=(DRAWS, n))
    return np.array([hill1(pool[row]) / n for row in idx])


def run():
    rng = np.random.default_rng(31337)
    rec = pd.read_csv("results/recipient_L1_L2.csv").set_index("gp")
    pa = pd.read_csv("results/per_animal_A_filter.csv")
    pa = pa[pa.cat_median == "filter"]

    print("predictive test against the clearance-only model")
    print(f"clearance range {C_RANGE[0]}-{C_RANGE[-1]} /day, "
          f"{DRAWS} resamples at each animal's own founder count\n")
    print(f"{'exp':>3} {'gp':>4} {'L1':>7} {'lambda':>7} {'p_obs':>8} "
          f"{'best C':>7} {'pred 5th':>9} {'pred 1st':>9} {'p-value':>8}  verdict")

    rows = []
    for _, r in pa.iterrows():
        gp = int(r.recipient)
        lam = r.lambda_donor
        if not np.isfinite(lam):
            continue
        L1 = float(rec.loc[gp, "L1"])

        best = None
        for C in C_RANGE:
            d = predictive(lam, C, L1, rng)
            if d is None:
                continue
            # most favourable to clearance = lowest 5th percentile
            p5 = float(np.quantile(d, 0.05))
            if best is None or p5 < best[1]:
                best = (C, p5, float(np.quantile(d, 0.01)),
                        float(np.mean(d <= r.p_obs)))

        C_b, p5, p1, pval = best
        excluded = pval < 0.05
        rows.append({"experiment": int(r.experiment), "gp": gp, "L1": L1,
                     "lambda": lam, "p_obs": r.p_obs, "best_C": C_b,
                     "pred_p05": p5, "pred_p01": p1, "pvalue": pval,
                     "excluded_at_5pct": bool(excluded)})
        print(f"{int(r.experiment):>3} {gp:>4} {L1:>7.1f} {lam:>7.3f} "
              f"{r.p_obs:>8.4f} {C_b:>7.1f} {p5:>9.4f} {p1:>9.4f} "
              f"{pval:>8.4f}  "
              + ("excluded" if excluded else "NOT excluded"))

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/clearance_predictive.csv", index=False)

    n = int(df.excluded_at_5pct.sum())
    print()
    print(f"{n} of {len(df)} animals fall below the 5th percentile of the")
    print("clearance-only predictive distribution at the most favourable")
    print("clearance rate in the examined range.")
    print()
    print("Comparison with the earlier, weaker statement:")
    print("  against a predicted MEAN,       9 of 12 fell below")
    print(f"  against a predictive 5th pct,   {n} of {len(df)} fall below")
    print("\nwrote results/clearance_predictive.csv")


if __name__ == "__main__":
    run()
