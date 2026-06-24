"""
Reproduce the manuscript table tab:q_vs_G02 (asymptotic versus finite-time
growth-only extinction probabilities at the three A quartiles).

Columns: A, q, q_MC, G(0,2), 1-q.

- q       : ultimate extinction probability, smallest root in (0, 1) of
            A q^B - (A+C) q + C = 0 (Eq. eq:qfixed), via brentq.
- q_MC    : Monte Carlo estimate of q from 10^6 independent branching-process
            simulations with fixed seed 12345 (the value reported in the
            caption of tab:q_vs_G02).
- G(0,2)  : finite-time growth-only extinction probability at t = 2 days,
            via the analytical method-of-steps recursion
            (Eq. eq:reconstruct_from_steps_main),
            evaluated by solve_G_method_of_steps_ivp at
            rtol = 1e-12, atol = 1e-14 (the manuscript's stated solver).

Parameters: B = 10, C = 4.8 day^-1, T_L = 0.25 days.
A quartiles from the stability-filtered inoculated animals (n = 23):
    Q1 = 1.1374, Median = 1.6964, Q3 = 2.4014.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.viral_growth import G_eq_all_steps


# -- Parameters --------------------------------------------------
B = 10
C = 4.8
TL = 0.25

# A quartiles (full precision, from run_lambda_pipeline.py output).
A_vals = {
    "Q1":      1.1373940865613634,
    "Median":  1.6964397112043428,
    "Q3":      2.401361268190292,
}

# Monte Carlo settings (must match the manuscript caption).
N_SIM = 1_000_000
MC_SEED = 12345
# Cap above which a lineage is counted as surviving rather than waiting for
# it to grow further. From any population n the remaining extinction
# probability is q^n, so the bias from a finite cap is bounded by q^MC_CAP.
# For our three quartiles (q = 0.84, 0.75, 0.67) and MC_CAP = 50:
# q^50 = 1.9e-4, 1.4e-6, 4.6e-9, all at or below the MC sampling noise
# 1/sqrt(N_SIM) = 1e-3 for N_SIM = 1e6. So the cap does not affect the
# 4-decimal q_MC.
MC_CAP = 50


# -- q from the fixed-point equation -----------------------------
def q_ultimate(A):
    """Smallest root of A q^B - (A+C) q + C = 0 in (0, 1)."""
    mu = A + C
    return brentq(lambda q: A * q**B - mu * q + C, 1e-12, 1 - 1e-12)


# -- Monte Carlo extinction probability --------------------------
def mc_extinction_prob(A, B, C, n_sim=N_SIM, cap=MC_CAP, rng=None):
    """
    Simulate the lineage as a Bienayme-Galton-Watson process with the
    offspring law of Eq. eq:qfixed: with probability A/(A+C) each
    individual produces B offspring (successful infection), otherwise it
    produces 0 (clearance before infection). Return the fraction of
    simulated lineages that go extinct before exceeding `cap`.

    Vectorized across simulations: at each round we draw a binomial for
    the still-undecided lineages in parallel and prune those that have
    gone extinct (pop = 0) or exceeded `cap`.
    """
    if rng is None:
        rng = np.random.default_rng()
    p_infect = A / (A + C)
    populations = np.ones(n_sim, dtype=np.int64)
    extinct = 0
    while populations.size > 0:
        n_success = rng.binomial(populations, p_infect)
        populations = B * n_success
        extinct += int(np.count_nonzero(populations == 0))
        undecided = (populations > 0) & (populations < cap)
        populations = populations[undecided]
    return extinct / n_sim


# -- Reproduce the table -----------------------------------------
print(f"Reproducing tab:q_vs_G02")
print(f"Monte Carlo: {N_SIM:,} simulations, seed = {MC_SEED}\n")
print(f"{'Quantile':<10} {'A':>8} {'q':>12} {'q_MC':>12} "
      f"{'G(0,2)':>12} {'1-q':>12}")
print("-" * 72)

rng = np.random.default_rng(MC_SEED)

for label, A in A_vals.items():
    q = q_ultimate(A)
    q_mc = mc_extinction_prob(A, B, C, n_sim=N_SIM, rng=rng)
    G02 = float(G_eq_all_steps(0.0, 2.0, A, C, TL, B))
    print(f"{label:<10} {A:8.4f} {q:12.6f} {q_mc:12.6f} "
          f"{G02:12.6f} {1-q:12.6f}")
