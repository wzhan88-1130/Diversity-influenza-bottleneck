"""Assess the Hill-ratio approximation with simulated lineages (S10).

Compare the represented fraction with the PGF prediction. Compute the Hill
ratio from realized abundances and invert it with the same estimator used on
the recipient data.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.models.viral_growth import G_eq_all_steps
from src.inference.D_estimation import solve_D


# forward simulator

def simulate_free_virions(n_lineages, A, C, TL, B, t_end, rng,
                          max_generations=64, cap=20_000_000):
    """
    Simulate the attachment-lysis branching process for n_lineages founders,
    each starting as a single free virion at time 0.

    A free virion waits Exp(A + C).  With probability A/(A+C) it infects a
    cell, which bursts into B free virions after a fixed eclipse TL; otherwise
    it is cleared.  A virion whose event time exceeds t_end is still free at
    t_end and is counted.

    Generations are processed as whole cohorts, so the loop runs only a few
    times regardless of population size.

    Returns
    -------
    n_free : (n_lineages,) int array
        Free virions per lineage at t_end.
    n_latent : (n_lineages,) int array
        Infected cells per lineage that will burst after t_end.  These are
        lineages that are not extinct even where n_free == 0.
    """
    mu = A + C
    p_infect = A / mu

    n_free = np.zeros(n_lineages, dtype=np.int64)
    n_latent = np.zeros(n_lineages, dtype=np.int64)

    # Current cohort: birth time and owning lineage for each free virion.
    birth = np.zeros(n_lineages, dtype=float)
    owner = np.arange(n_lineages, dtype=np.int64)

    for _ in range(max_generations):
        if birth.size == 0:
            break

        tau = rng.exponential(1.0 / mu, size=birth.size)
        t_event = birth + tau

        # Still free at readout.
        still_free = t_event > t_end
        if np.any(still_free):
            n_free += np.bincount(owner[still_free], minlength=n_lineages)

        # The rest resolve before readout: infect or get cleared.
        resolved = ~still_free
        if not np.any(resolved):
            break

        infects = resolved & (rng.random(birth.size) < p_infect)
        if not np.any(infects):
            break

        burst_time = t_event[infects] + TL
        burst_owner = owner[infects]

        # Bursts after readout leave a latent infected cell behind.
        late = burst_time > t_end
        if np.any(late):
            n_latent += np.bincount(burst_owner[late], minlength=n_lineages)

        in_time = ~late
        if not np.any(in_time):
            break

        birth = np.repeat(burst_time[in_time], B)
        owner = np.repeat(burst_owner[in_time], B)

        if birth.size > cap:
            raise RuntimeError(
                f"population exceeded cap ({birth.size} > {cap}); "
                "lower n_lineages or t_end"
            )

    return n_free, n_latent


def hill1(counts):
    """Hill number of order 1, exp(Shannon), from absolute abundances."""
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    p = counts / counts.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


# one replicate

def one_replicate(L1, A, C, TL, B, D_true, dt, rng):
    """
    Grow L1 founder lineages for dt, filter each free virion independently
    with probability D_true, then measure what the pipeline would measure.
    """
    n_free, n_latent = simulate_free_virions(L1, A, C, TL, B, dt, rng)

    survivors = rng.binomial(n_free, D_true) if D_true < 1.0 else n_free

    n_surviving_lineages = int(np.count_nonzero(survivors))
    surv_frac = n_surviving_lineages / L1

    # The pipeline resets at t1 and treats the L1 lineages as equally abundant
    # effective founders, so H1 = log(L1) and L1_hill = L1 by construction.
    hill_ratio = hill1(survivors) / L1

    # Lineages with no free virions but a pending burst: not extinct, but
    # invisible to G(0, t) and to sequencing of free virions.
    hidden = int(np.count_nonzero((survivors == 0) & (n_latent > 0)))

    return {
        "surv_frac": surv_frac,
        "hill_ratio": hill_ratio,
        "mean_size_surviving": float(survivors[survivors > 0].mean())
        if n_surviving_lineages else 0.0,
        "hidden_latent_frac": hidden / L1,
    }


# experiment grid

def run(n_reps=200, seed=20261020):
    # Manuscript parameters (Eq. 12) and the three A quantiles of Table 4.
    C, TL, B, dt = 4.8, 0.25, 10, 1.0
    A_values = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}

    # D values spanning the manuscript's estimates (Tables 5, 9).
    D_values = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]

    # E2-like and E1-like founder counts.
    L1_values = [100, 800]

    rng = np.random.default_rng(seed)
    rows = []

    for A_label, A in A_values.items():
        for L1 in L1_values:
            for D_true in D_values:
                # What Eq. (18) predicts for this (A, D).
                theory_surv = 1.0 - float(
                    G_eq_all_steps(x=1.0 - D_true, t=dt, A=A, C=C, TL=TL, B=B)
                )

                reps = [one_replicate(L1, A, C, TL, B, D_true, dt, rng)
                        for _ in range(n_reps)]
                rep_df = pd.DataFrame(reps)

                mean_hill_ratio = float(rep_df["hill_ratio"].mean())

                # Invert Eq. (18) on the simulated Hill ratio, exactly as the
                # pipeline does on the observed one.
                D_hat, needs_filter, baseline = solve_D(
                    p_obs=mean_hill_ratio, delta_t=dt,
                    A=A, C=C, TL=TL, B=B,
                )

                rows.append({
                    "A_label": A_label,
                    "A": A,
                    "L1": L1,
                    "D_true": D_true,
                    "theory_surv": theory_surv,
                    "surv_frac_sim": float(rep_df["surv_frac"].mean()),
                    "hill_ratio_sim": mean_hill_ratio,
                    "hill_over_surv": mean_hill_ratio
                    / float(rep_df["surv_frac"].mean())
                    if rep_df["surv_frac"].mean() > 0 else np.nan,
                    "mean_size_surviving": float(
                        rep_df["mean_size_surviving"].mean()),
                    "hidden_latent_frac": float(
                        rep_df["hidden_latent_frac"].mean()),
                    "D_hat": D_hat,
                    "D_hat_over_D_true": D_hat / D_true
                    if (D_hat is not None and not np.isnan(D_hat)) else np.nan,
                    "needs_filter": needs_filter,
                    "baseline": baseline,
                })

                print(
                    f"A={A_label:<6s} L1={L1:<4d} D_true={D_true:<7.3f} "
                    f"| theory={theory_surv:.4f} sim={rows[-1]['surv_frac_sim']:.4f} "
                    f"| hill={mean_hill_ratio:.4f} "
                    f"| D_hat={D_hat:.5f} "
                    f"({rows[-1]['D_hat_over_D_true']:.3f}x)"
                )

    out = pd.DataFrame(rows)
    dest = Path("results/sim_check_hill_estimator.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    return out


if __name__ == "__main__":
    run()
