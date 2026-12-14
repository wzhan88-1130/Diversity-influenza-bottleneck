"""Estimate A from pooled stochastic barcode lineages (Section S6.2).

Resample from a pool of paired single-lineage outcomes to study how founder
count and assay error affect recovery from aggregate titers.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from scripts.sim_check_A_recovery import (
    lambda_from_A, LAMBDA_CRIT, C_FIX, TL_FIX, B_FIX,
)

N_POOL = 50_000      # single lineages simulated once
N_REPS = 500         # aggregate replicates per setting
SIGMA = 0.25         # log10 plaque-assay error per measurement


def simulate_lineages_two_times(n_lineages, A, C, TL, B, t1, t2, rng,
                                max_generations=64):
    """
    Free-virion count per lineage at t1 and at t2, for n_lineages founders each
    starting as one free virion at time 0.

    A virion born at s with lifetime tau is free at time t when s <= t < s+tau.
    If it infects before t2 the burst arrives TL later; bursts after t2 are
    irrelevant to either readout and are dropped, which bounds the work.
    """
    mu = A + C
    p_infect = A / mu

    n1 = np.zeros(n_lineages, dtype=np.int64)
    n2 = np.zeros(n_lineages, dtype=np.int64)

    birth = np.zeros(n_lineages, dtype=float)
    owner = np.arange(n_lineages, dtype=np.int64)

    for _ in range(max_generations):
        if birth.size == 0:
            break

        tau = rng.exponential(1.0 / mu, size=birth.size)
        t_event = birth + tau

        free1 = (birth <= t1) & (t_event > t1)
        if np.any(free1):
            n1 += np.bincount(owner[free1], minlength=n_lineages)

        free2 = (birth <= t2) & (t_event > t2)
        if np.any(free2):
            n2 += np.bincount(owner[free2], minlength=n_lineages)

        # Only infections resolving before t2 can matter for either readout.
        infects = (t_event <= t2) & (rng.random(birth.size) < p_infect)
        if not np.any(infects):
            break

        burst_time = t_event[infects] + TL
        burst_owner = owner[infects]
        in_time = burst_time <= t2
        if not np.any(in_time):
            break

        birth = np.repeat(burst_time[in_time], B)
        owner = np.repeat(burst_owner[in_time], B)

    return n1, n2


def estimate_A(V1, V2, sigma, rng):
    """The manuscript's estimator applied to two noisy log10 titers."""
    y1 = np.log10(np.maximum(V1, 1e-300)) + rng.normal(0, sigma, size=np.shape(V1))
    y2 = np.log10(np.maximum(V2, 1e-300)) + rng.normal(0, sigma, size=np.shape(V2))
    lam = np.log(10) * (y2 - y1)
    A = np.full(np.shape(lam), np.nan)
    ok = lam < LAMBDA_CRIT
    A[ok] = (lam[ok] + C_FIX) / (B_FIX * np.exp(-lam[ok] * TL_FIX) - 1.0)
    return lam, A


def run(A_true=1.6964, t1=1.0, t2=2.0, seed=4242):
    rng = np.random.default_rng(seed)
    lam_true = lambda_from_A(A_true)

    print(f"A_true = {A_true:.4f}   lambda_true = {lam_true:.4f} /day "
          f"(asymptotic, from the characteristic equation)")
    print(f"simulating a pool of {N_POOL:,} independent lineages ...")

    n1, n2 = simulate_lineages_two_times(
        N_POOL, A_true, C_FIX, TL_FIX, B_FIX, t1, t2, rng)

    alive1 = n1 > 0
    print(f"  lineages with free virions at day {t1:.0f}: "
          f"{alive1.mean():.3f}   at day {t2:.0f}: {(n2 > 0).mean():.3f}")
    print(f"  mean free virions per founder: day {t1:.0f} = {n1.mean():.2f}, "
          f"day {t2:.0f} = {n2.mean():.2f}")
    print(f"  implied mean-growth rate ln(E[N2]/E[N1]) = "
          f"{np.log(n2.mean() / n1.mean()):.4f} /day")

    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)

    # Part A: aggregate recovery vs founder count
    rows = []
    for n_founders in (100, 1_000, 10_000, 50_000):
        for sigma in (0.0, SIGMA):
            idx = rng.integers(0, N_POOL, size=(N_REPS, n_founders))
            V1 = n1[idx].sum(axis=1).astype(float)
            V2 = n2[idx].sum(axis=1).astype(float)
            good = (V1 > 0) & (V2 > 0)
            lam, A = estimate_A(V1[good], V2[good], sigma, rng)
            A = A[np.isfinite(A) & (A > 0)]
            rows.append({
                "n_founders": n_founders,
                "sigma_log10": sigma,
                "lambda_median": float(np.median(lam)),
                "lambda_sd": float(np.std(lam)),
                "A_median": float(np.median(A)),
                "A_q025": float(np.quantile(A, 0.025)),
                "A_q975": float(np.quantile(A, 0.975)),
                "A_cv_pct": float(100 * A.std() / A.mean()),
                "rel_bias_pct": float(100 * (np.median(A) - A_true) / A_true),
            })

    pa = pd.DataFrame(rows)
    print()
    print("=" * 100)
    print("Part A  aggregate titer built from independent lineages, sampled one day apart")
    print("=" * 100)
    print(pa.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    pa.to_csv(out / "sim_lineage_resolved_A_aggregate.csv", index=False)

    # Part B: the lineages inside that aggregate
    both = (n1 > 0) & (n2 > 0)
    per_lineage_lam = np.log(n2[both] / n1[both])
    q = np.quantile(per_lineage_lam, [0.025, 0.25, 0.5, 0.75, 0.975])

    print()
    print("=" * 100)
    print("Part B  growth rates of the individual lineages making up that titer")
    print("=" * 100)
    print(f"  lineages present on both days      {both.mean():.3f} of founders")
    print(f"  per-lineage ln(N2/N1), median      {q[2]:.3f} /day")
    print(f"  per-lineage ln(N2/N1), Q1 to Q3    {q[1]:.3f} to {q[3]:.3f}")
    print(f"  per-lineage ln(N2/N1), 95% range   {q[0]:.3f} to {q[4]:.3f}")
    print(f"  asymptotic lambda for comparison   {lam_true:.3f} /day")
    print(f"  fraction of day-1 lineages extinct by day 2  "
          f"{(alive1 & (n2 == 0)).sum() / max(alive1.sum(), 1):.3f}")

    pd.DataFrame({"per_lineage_log_growth": per_lineage_lam}).to_csv(
        out / "sim_lineage_resolved_A_perlineage.csv", index=False)

    print()
    print(f"wrote {out / 'sim_lineage_resolved_A_aggregate.csv'}")


if __name__ == "__main__":
    run()
