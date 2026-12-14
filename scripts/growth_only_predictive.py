"""Compare each observed Hill ratio with its growth-only prediction (S8).

Resample single-lineage branching outcomes using either a fixed A or an
ensemble of donor-derived infection rates. Report both predictive tails and
apply the Holm adjustment to the lower-tail probabilities.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.models.viral_growth import G_eq_all_steps
from scripts.sim_check_hill_estimator import simulate_free_virions, hill1

C, TL, B, DT = 4.8, 0.25, 10, 1.0
A_VALUES = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}
ALPHA = 0.05

POOL = 1_000_000          # lineages per fixed A
DRAWS = 10_000            # simulated animals per fixed A
POOL_ENSEMBLE = 20_000    # lineages per A in the ensemble
DRAWS_ENSEMBLE = 500      # simulated animals per A in the ensemble


def hill_ratios(pool, n, draws, rng):
    idx = rng.integers(0, pool.size, size=(draws, n))
    return np.array([hill1(pool[row]) / n for row in idx])


def tails(ratios, p_obs):
    return float(np.mean(ratios <= p_obs)), float(np.mean(ratios >= p_obs))


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((p.size - np.arange(p.size)) * p[order])
    out = np.empty(p.size)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def outcome(p_low, p_high):
    if p_low < ALPHA:
        return "below"
    if p_high < ALPHA:
        return "above"
    return "within"


def run(seed=20261105):
    rng = np.random.default_rng(seed)

    rec = pd.read_csv("results/recipient_D_hat.csv")
    rec = rec[rec["category"] != "expansion_outlier"].reset_index(drop=True)

    A_all = pd.read_csv("results/per_animal_A_filter.csv")["A_own"].dropna().to_numpy()
    print(f"{A_all.size} per-animal A values for the ensemble, "
          f"range {A_all.min():.3f} to {A_all.max():.3f}")

    pools = {label: simulate_free_virions(POOL, A, C, TL, B, DT, rng)[0]
             for label, A in A_VALUES.items()}
    ensemble = [simulate_free_virions(POOL_ENSEMBLE, A, C, TL, B, DT, rng)[0]
                for A in A_all]

    rows = []
    for r in rec.itertuples():
        n = max(int(round(r.L1)), 1)
        row = {"experiment": int(r.experiment), "gp": int(r.gp), "L1": r.L1,
               "p_obs": r.p_obs, "heuristic": r.category}
        for label, pool in pools.items():
            ratios = hill_ratios(pool, n, DRAWS, rng)
            p_low, p_high = tails(ratios, r.p_obs)
            row[f"p05_{label}"] = float(np.quantile(ratios, 0.05))
            row[f"p50_{label}"] = float(np.quantile(ratios, 0.50))
            row[f"p95_{label}"] = float(np.quantile(ratios, 0.95))
            row[f"p_low_{label}"] = p_low
            row[f"p_high_{label}"] = p_high
            row[f"outcome_{label}"] = outcome(p_low, p_high)

        ratios = np.concatenate([hill_ratios(pool, n, DRAWS_ENSEMBLE, rng)
                                 for pool in ensemble])
        p_low, p_high = tails(ratios, r.p_obs)
        row["p05_ensemble"] = float(np.quantile(ratios, 0.05))
        row["p95_ensemble"] = float(np.quantile(ratios, 0.95))
        row["p_low_ensemble"] = p_low
        row["p_high_ensemble"] = p_high
        row["outcome_ensemble"] = outcome(p_low, p_high)
        rows.append(row)
        print(f"GP{row['gp']:02d} done", flush=True)

    out = pd.DataFrame(rows)
    for label in list(A_VALUES) + ["ensemble"]:
        out[f"p_low_holm_{label}"] = holm(out[f"p_low_{label}"])

    baselines = {label: 1.0 - float(G_eq_all_steps(x=0.0, t=DT, A=A, C=C, TL=TL, B=B))
                 for label, A in A_VALUES.items()}
    print("\nbaselines 1 - G(0,1):", {k: round(v, 4) for k, v in baselines.items()})

    columns = ["experiment", "gp", "L1", "p_obs", "heuristic", "p05_Median",
               "p50_Median", "p95_Median", "p_low_Median", "p_low_holm_Median",
               "p_high_Median", "outcome_Median", "p05_ensemble", "p95_ensemble",
               "p_low_ensemble", "p_low_holm_ensemble", "p_high_ensemble",
               "outcome_ensemble"]
    pd.set_option("display.width", 250)
    print(out[columns].round(4).to_string(index=False))

    for label in list(A_VALUES) + ["ensemble"]:
        print(f"\n{label}: outcome by heuristic class")
        print(pd.crosstab(out["heuristic"], out[f"outcome_{label}"]).to_string())
        print("  below after Holm:",
              [f"GP{g:02d}" for g in out.loc[out[f'p_low_holm_{label}'] < ALPHA, 'gp']])

    dest = Path("results/growth_only_predictive.csv")
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    run()
