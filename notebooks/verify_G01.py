"""
Reproduce the Growth-only baseline (manuscript Table tab:growth-only-baseline)
and verify convergence of G(0,t) -> q at t = 1, 2 days for the three
representative infection rates from Table tab:q_vs_G02.

Uses the analytical method-of-steps recursion G_eq_all_steps
(Eq. eq:reconstruct_from_steps_main), per the manuscript's stated
solution method. As a cross-check, also runs the DDE solver
solve_G_jitcdde_pgf and reports the difference (expected to be
~1e-7, consistent with the Appendix A verification figure).

Parameters: B = 10, C = 4.8 day^-1, T_L = 0.25 days.
A values from the inferred infection-rate quartiles
(stability-filtered, n = 23): Q1 = 1.1374, Median = 1.6964, Q3 = 2.4014.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Analytical method-of-steps recursion (manuscript's stated method).
from src.models.viral_growth import G_eq_all_steps, solve_G_jitcdde_pgf


# -- Parameters --------------------------------------------------
B = 10
C = 4.8      # day^-1
TL = 0.25    # days

A_vals = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}


def q_ultimate(A):
    """Smallest root of A q^B - (A+C) q + C = 0 in (0, 1)."""
    mu = A + C
    return brentq(lambda q: A * q**B - mu * q + C, 1e-12, 1 - 1e-12)


def Rvir(A):
    return A * B / (A + C)


# -- Growth-only baseline (reproduces Table: growth-only-baseline) -----
print("=" * 72)
print("Growth-only baseline at the three infection-rate quartiles")
print(f"Parameters: B = {B}, C = {C} day^-1, T_L = {TL} days")
print("=" * 72)
print(f"{'Quantile':<8} {'A':>8} {'R_vir':>7} {'G(0,1)':>10} {'1-G(0,1)':>10}")
print("-" * 72)
for label, A in A_vals.items():
    G01 = float(G_eq_all_steps(0.0, 1.0, A, C, TL, B))
    print(f"{label:<8} {A:8.4f} {Rvir(A):7.2f} {G01:10.4f} {1-G01:10.4f}")

# -- Convergence G(0,t) -> q (reproduces the convergence paragraph) ----
print()
print("=" * 72)
print("Convergence of the finite-time extinction probability to q")
print("=" * 72)
print(f"{'Quantile':<8} {'A':>8} {'G(0,1)':>10} {'q':>10} "
      f"{'|1-G(0,1) - (1-q)| / (1-q)':>30}")
print("-" * 72)
for label, A in A_vals.items():
    G01 = float(G_eq_all_steps(0.0, 1.0, A, C, TL, B))
    q = q_ultimate(A)
    rel = abs((1 - G01) - (1 - q)) / (1 - q) * 100
    print(f"{label:<8} {A:8.4f} {G01:10.6f} {q:10.6f} {rel:29.2f}%")

# -- G(0,2) (reproduces the G(0,2) column of Table: q_vs_G02) ----------
print()
print("=" * 72)
print("G(0,2) reproduction (cf. Table tab:q_vs_G02)")
print("=" * 72)
print(f"{'Quantile':<8} {'A':>8} {'G(0,2)':>10} {'q':>10} {'|G(0,2) - q|':>14}")
print("-" * 72)
for label, A in A_vals.items():
    G02 = float(G_eq_all_steps(0.0, 2.0, A, C, TL, B))
    q = q_ultimate(A)
    print(f"{label:<8} {A:8.4f} {G02:10.6f} {q:10.6f} {abs(G02-q):14.2e}")

# -- Cross-check: analytical recursion vs DDE solver -------------------
print()
print("=" * 72)
print("Cross-check: analytical method-of-steps vs DDE solver (jitcdde)")
print("Manuscript reports agreement to ~3e-7 across solvers (Appendix A).")
print("=" * 72)
print(f"{'Quantile':<8} {'A':>8} {'G_ana(0,1)':>12} {'G_dde(0,1)':>12} {'|diff|':>12}")
print("-" * 72)
for label, A in A_vals.items():
    G_ana = float(G_eq_all_steps(0.0, 1.0, A, C, TL, B))
    G_dde = float(solve_G_jitcdde_pgf(x=0.0, t_eval=1.0, A=A, C=C, B=B, TL=TL))
    print(f"{label:<8} {A:8.4f} {G_ana:12.7f} {G_dde:12.7f} {abs(G_ana-G_dde):12.2e}")
