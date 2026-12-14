"""
Hill-ratio limit of Eq. (18), and its effect on the per-animal filter estimates.

The manuscript estimates the recipient-side filter from

    p_obs = L2 / L1  ~=  1 - G(1 - D, dt)                         (Eq. 18)

scripts/sim_check_hill_estimator.py shows by simulation that the right side is
the fraction of lineages that survive, while the Hill ratio on the left sits
below it.  This script gives the limit of that Hill ratio and applies it.

Let S ~ Binomial(N(dt), D) be the virions of one lineage that pass the filter,
with S = 0 when the lineage is lost.  For L1 equally represented single-virion
founders, the total is T ~= L1 E[S], so that

    H = ln T - sum_i S_i ln S_i / T  ->  ln(L1 E[S]) - E[S ln S] / E[S]

and therefore

    L2 / L1  ->  E[S] exp(-E[S ln S] / E[S])     as L1 -> infinity.

The expectations are taken over a large simulated pool of N(dt).

  Part A  Eq. (18) against this limit over the D grid of
          sim_check_hill_estimator.py, and the growth-only ceiling at each A.
  Part B  D-hat per filter-needed animal from Eq. (18) and from the limit, and
          the richness-to-Hill ratio R2/L2, observed and simulated at the
          fitted D-hat.
  Part C  D-hat from Eq. (18) with m founders per lineage, 1 - G^m.

Run from the project root:

    python -m scripts.eq18_hill_limit
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from scipy.stats import binom

from src.models.viral_growth import G_eq_all_steps
from scripts.sim_check_hill_estimator import simulate_free_virions, hill1

C, TL, B, DT = 4.8, 0.25, 10, 1.0
A_VALUES = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}
D_VALUES = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
M_VALUES = [1, 2, 5, 20]

N_POOL = 6_000_000
BATCH = 500_000


def simulate_pool(A, rng):
    """Free virions per lineage at DT, as counts of each distinct value."""
    parts = [simulate_free_virions(BATCH, A, C, TL, B, DT, rng)[0]
             for _ in range(N_POOL // BATCH)]
    values, counts = np.unique(np.concatenate(parts), return_counts=True)
    return values, counts / counts.sum()


def hill_limit(D, values, weights):
    """E[S] exp(-E[S ln S] / E[S]) with S ~ Binomial(N(DT), D)."""
    mean_s, mean_slns = 0.0, 0.0
    for n, w in zip(values[values > 0], weights[values > 0]):
        s = np.arange(1, n + 1)
        pmf = binom.pmf(s, n, D)
        mean_s += w * np.sum(s * pmf)
        mean_slns += w * np.sum(s * np.log(s) * pmf)
    return mean_s * np.exp(-mean_slns / mean_s)


def survival(D, A):
    return 1.0 - float(G_eq_all_steps(x=1.0 - D, t=DT, A=A, C=C, TL=TL, B=B))


def part_a(pools):
    rows = []
    for label, A in A_VALUES.items():
        values, weights = pools[label]
        for D in D_VALUES:
            eq18, limit = survival(D, A), hill_limit(D, values, weights)
            rows.append({"A_label": label, "A": A, "D": D, "eq18": eq18,
                         "hill_limit": limit, "limit_over_eq18": limit / eq18})
    return pd.DataFrame(rows)


def part_b(values, weights, rng, A=A_VALUES["Median"]):
    D_df = pd.read_csv("results/recipient_D_hat.csv")
    L_df = pd.read_csv("results/recipient_L1_L2.csv")
    df = D_df.merge(L_df[["experiment", "gp", "R2"]], on=["experiment", "gp"])
    ceiling = hill_limit(1.0, values, weights)

    rows = []
    for r in df[df["category"] == "filter_needed"].itertuples():
        D_limit = np.nan
        if r.p_obs < ceiling:
            D_limit = brentq(lambda D: hill_limit(D, values, weights) - r.p_obs,
                             1e-6, 1.0, xtol=1e-7)

        # Same founder count and fitted D-hat as the animal.
        L1 = int(round(r.L1))
        n_reps = max(300, 300_000 // L1)
        rich, hill = [], []
        for _ in range(n_reps):
            s = rng.binomial(simulate_free_virions(L1, A, C, TL, B, DT, rng)[0],
                             r.D_Median)
            rich.append(np.count_nonzero(s))
            hill.append(hill1(s))

        rows.append({
            "experiment": int(r.experiment), "gp": int(r.gp),
            "L1": r.L1, "L2": r.L2, "p_obs": r.p_obs, "R2": r.R2,
            "D_eq18": r.D_Median, "D_limit": D_limit,
            "D_limit_over_eq18": D_limit / r.D_Median,
            "R2_over_L2_obs": r.R2 / r.L2,
            "R2_over_L2_sim": np.mean(rich) / np.mean(hill),
            "residual_eq18": r.p_obs - survival(r.D_Median, A),
        })
    return pd.DataFrame(rows), ceiling


def part_c(p_values, A=A_VALUES["Median"]):
    rows = []
    for p in p_values:
        for m in M_VALUES:
            def f(D):
                G = float(G_eq_all_steps(x=1.0 - D, t=DT, A=A, C=C, TL=TL, B=B))
                return G**m - (1.0 - p)
            rows.append({"p_obs": p, "m": m, "D": brentq(f, 1e-14, 1.0, xtol=1e-12)})
    return pd.DataFrame(rows)


def run(seed=20261103):
    rng = np.random.default_rng(seed)
    pools = {label: simulate_pool(A, rng) for label, A in A_VALUES.items()}

    a = part_a(pools)
    print(a.round(5).to_string(index=False))

    b, ceiling = part_b(*pools["Median"], rng)
    print(f"\nHill-limit ceiling at the median A: {ceiling:.4f}")
    print(b.round(5).to_string(index=False))

    # GP46 sits above the ceiling, so growth alone reaches its contraction.
    D_all = b["D_limit"].fillna(1.0)
    print(f"\nmedian D: Eq. 18 {b['D_eq18'].median():.5f}, limit {D_all.median():.5f}")
    print(f"Q1-Q3 D:  Eq. 18 {b['D_eq18'].quantile(.25):.5f}-{b['D_eq18'].quantile(.75):.5f}, "
          f"limit {D_all.quantile(.25):.5f}-{D_all.quantile(.75):.5f}")
    print(f"max |residual| of Eq. 18: {b['residual_eq18'].abs().max():.2e}")

    c = part_c(b["p_obs"].to_numpy())
    print("\n", c.pivot(index="p_obs", columns="m", values="D").to_string())

    outputs = {"eq18_hill_limit": a, "eq18_per_animal": b, "eq18_founders": c}
    for name, table in outputs.items():
        dest = Path(f"results/{name}.csv")
        table.to_csv(dest, index=False)
        print(f"wrote {dest}")


if __name__ == "__main__":
    run()
