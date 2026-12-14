"""Repeat the filtering and predictive comparisons with multiple founders.

For m independent founders per lineage, representation has probability
1 - G(1 - D, dt)**m. Treat m as a sensitivity parameter (Section S11.2).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq

from src.models.viral_growth import G_eq_all_steps
from scripts.sim_check_hill_estimator import simulate_free_virions, hill1
from scripts.growth_only_predictive import tails, outcome

C, TL, B, DT = 4.8, 0.25, 10, 1.0
A = 1.6964
M_VALUES = [1, 2, 5, 20, 100]

POOL = 1_000_000
DRAWS = 2_000


def G(D):
    return float(G_eq_all_steps(x=1.0 - D, t=DT, A=A, C=C, TL=TL, B=B))


def solve_D(p_obs, m):
    """D-hat from 1 - G(1 - D, dt)^m = p_obs, or 1 if p_obs is above the baseline."""
    if p_obs >= 1.0 - G(1.0)**m:
        return 1.0
    return brentq(lambda D: G(D)**m - (1.0 - p_obs), 1e-14, 1.0, xtol=1e-12)


def hill_ratios(pool, n, m, rng):
    out = np.empty(DRAWS)
    for i in range(DRAWS):
        draws = pool[rng.integers(0, pool.size, size=n * m)]
        out[i] = hill1(draws.reshape(n, m).sum(axis=1)) / n
    return out


def run(seed=20261106):
    rng = np.random.default_rng(seed)
    pool = simulate_free_virions(POOL, A, C, TL, B, DT, rng)[0]

    rec = pd.read_csv("results/recipient_D_hat.csv")
    rec = rec[rec["category"] != "expansion_outlier"].reset_index(drop=True)
    twelve = rec["category"] == "filter_needed"

    per_animal, summary = [], []
    for m in M_VALUES:
        baseline = 1.0 - G(1.0)**m
        D_hat = rec["p_obs"].apply(lambda p: solve_D(p, m))

        rows = []
        for r in rec.itertuples():
            n = max(int(round(r.L1)), 1)
            ratios = hill_ratios(pool, n, m, rng)
            p_low, p_high = tails(ratios, r.p_obs)
            rows.append({
                "m": m, "experiment": int(r.experiment), "gp": int(r.gp),
                "L1": r.L1, "p_obs": r.p_obs, "D_hat": D_hat[r.Index],
                "pred_p05": float(np.quantile(ratios, 0.05)),
                "pred_p50": float(np.quantile(ratios, 0.50)),
                "pred_p95": float(np.quantile(ratios, 0.95)),
                "p_low": p_low, "p_high": p_high,
                "outcome": outcome(p_low, p_high),
            })
        table = pd.DataFrame(rows)
        per_animal.append(table)

        non_e1 = table[table["experiment"] != 1]
        summary.append({
            "m": m, "baseline": baseline,
            "below_threshold": int((rec["p_obs"] < baseline).sum()),
            "D_median_twelve": float(D_hat[twelve].median()),
            "D_min_twelve": float(D_hat[twelve].min()),
            "D_max_twelve": float(D_hat[twelve].max()),
            "pred_median": float(table["pred_p50"].median()),
            "below": int((table["outcome"] == "below").sum()),
            "within": int((table["outcome"] == "within").sum()),
            "above": int((table["outcome"] == "above").sum()),
            "below_nonE1": int((non_e1["outcome"] == "below").sum()),
            "within_nonE1": int((non_e1["outcome"] == "within").sum()),
            "above_nonE1": int((non_e1["outcome"] == "above").sum()),
            "above_animals": " ".join(f"GP{g:02d}" for g in table.loc[table["outcome"] == "above", "gp"]),
            "within_animals": " ".join(f"GP{g:02d}" for g in table.loc[table["outcome"] == "within", "gp"]),
        })
        print(f"m = {m} done", flush=True)

    summary = pd.DataFrame(summary)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(summary.round(5).to_string(index=False))

    Path("results").mkdir(exist_ok=True)
    pd.concat(per_animal).to_csv("results/multi_founder_predictive.csv", index=False)
    summary.to_csv("results/multi_founder_summary.csv", index=False)
    print("wrote results/multi_founder_predictive.csv and results/multi_founder_summary.csv")


if __name__ == "__main__":
    run()
