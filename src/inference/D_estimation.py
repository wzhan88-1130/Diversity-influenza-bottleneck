# src/inference/D_estimation.py

"""
Estimate the recipient-side filter parameter D-hat (Section 4.3 of the
manuscript) using the effective-interval formulation.

Model equation (Eq. eq:effective-interval):

    L2 / L1  approx  1 - G(1 - D,  Delta_t)

where Delta_t = t2 - t1 is the interval between the first two positive
days (in model-time units), and G(x, t) is the PGF of the free-virion
count under the branching process.

Solving for D:
    G(1 - D, Delta_t) = 1 - p_obs      where p_obs = L2 / L1.

Equivalently, find D in (0, 1] such that

    f(D) := G(1 - D, Delta_t) - (1 - p_obs) = 0.

G(x, t) is evaluated via the analytical method-of-steps recursion
(Eq. eq:reconstruct_from_steps_main, Appendix A), imported from
src.models.viral_growth. The root-find for D uses scipy.optimize.brentq,
the same solver used elsewhere for the q fixed-point of Eq. eq:qfixed.

Boundary cases:
    D = 1  ==>  G(0, Delta_t) = growth-only extinction probability.
    D = 0  ==>  G(1, Delta_t) = 1,  so 1 - G = 0  (all lineages lost).

If p_obs >= 1 - G(0, Delta_t), growth-only dynamics suffice (D = 1).
If p_obs <  1 - G(0, Delta_t), an additional filter D < 1 is needed.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.models.viral_growth import G_eq_all_steps


# ── core functions ────────────────────────────────────────

def growth_only_survival(delta_t, A, C, TL, B, **kw):
    """
    Growth-only survival probability over interval Δt:
        1 - G(0, Δt).

    This is the benchmark: if p_obs >= this value, no filter is needed.
    """
    G0 = G_eq_all_steps(x=0.0, t=delta_t, A=A, C=C, TL=TL, B=B, **kw)
    return 1.0 - G0


def solve_D(p_obs, delta_t, A, C, TL, B, tol=1e-12, **kw):
    """
    Solve for D from the effective-interval equation:

        G(1 - D, Δt) = 1 - p_obs.

    Parameters
    ----------
    p_obs : float
        Empirical contraction ratio L2/L1.
    delta_t : float
        Time interval (model units, typically 1 day).
    A, C, TL, B : float
        Branching-process parameters.

    Returns
    -------
    D_hat : float
        Estimated filter parameter.  D = 1 means no additional filter.
        Returns np.nan if no valid solution exists (e.g. p_obs > 1).
    needs_filter : bool
        True if p_obs < growth-only survival (D < 1 needed).
    baseline : float
        Growth-only survival probability 1 - G(0, Δt).
    """
    if p_obs <= 0 or np.isnan(p_obs):
        return np.nan, True, np.nan

    # Growth-only baseline
    baseline = growth_only_survival(delta_t, A, C, TL, B, **kw)

    # If p_obs >= baseline, growth-only is sufficient
    if p_obs >= baseline:
        return 1.0, False, baseline

    # Need D < 1.  Solve G(1-D, Δt) = 1 - p_obs.
    target = 1.0 - p_obs

    def objective(D):
        x = 1.0 - D
        G_val = G_eq_all_steps(x=x, t=delta_t, A=A, C=C, TL=TL, B=B, **kw)
        return G_val - target

    # At D = 1: G(0, Δt) = growth-only extinction.
    #   objective(1) = G(0, Δt) - (1 - p_obs)
    #   Since p_obs < baseline = 1 - G(0,Δt), we have 1 - p_obs > G(0,Δt),
    #   so objective(1) < 0.
    #
    # At D → 0+: G(1-ε, Δt) → G(1, Δt) = 1.
    #   objective(0+) = 1 - (1 - p_obs) = p_obs > 0.
    #
    # So the root is bracketed in (0, 1].

    # brentq is the same root-finder used for the q fixed-point
    # (Eq. eq:qfixed) elsewhere in the codebase.
    D_hat = brentq(objective, 1e-15, 1.0, xtol=tol)
    return D_hat, True, baseline


# ── batch computation ─────────────────────────────────────

def compute_D_for_recipients(
    L1_L2_df: pd.DataFrame,
    A_values: dict,
    C: float,
    TL: float,
    B: float,
) -> pd.DataFrame:
    """
    Compute D-hat for each recipient animal across multiple A values.

    Parameters
    ----------
    L1_L2_df : DataFrame
        Output of compute_L1_L2(), must contain columns:
        experiment, gp, delta_t, p_obs, p_obs_low, p_obs_high, L1, L2.
    A_values : dict
        e.g. {'Q1': 1.14, 'Median': 1.70, 'Q3': 2.40}.
    C, TL, B : float
        Fixed branching-process parameters.

    Returns
    -------
    DataFrame with D-hat estimates for each A value, plus diagnostics.
    """
    rows = []

    for _, rec in L1_L2_df.iterrows():
        exp = rec['experiment']
        gp  = rec['gp']
        dt  = rec['delta_t']
        p_obs = rec['p_obs']
        L1, L2 = rec['L1'], rec['L2']

        row = {
            'experiment': exp,
            'gp':         gp,
            'delta_t':    dt,
            'L1':         L1,
            'L2':         L2,
            'p_obs':      p_obs,
        }

        # Flag expansion outliers
        if p_obs > 5.0:
            row['category'] = 'expansion_outlier'
            for label in A_values:
                row[f'D_{label}'] = np.nan
                row[f'baseline_{label}'] = np.nan
                row[f'needs_filter_{label}'] = False
            rows.append(row)
            continue

        for label, A_val in A_values.items():
            D_hat, needs, baseline = solve_D(
                p_obs=p_obs, delta_t=dt,
                A=A_val, C=C, TL=TL, B=B,
            )
            row[f'D_{label}'] = D_hat
            row[f'baseline_{label}'] = baseline
            row[f'needs_filter_{label}'] = needs

        # Categorize
        needs_med = row.get('needs_filter_Median', False)
        if p_obs >= 1.0:
            row['category'] = 'no_contraction'
        elif not needs_med:
            row['category'] = 'growth_only_sufficient'
        else:
            row['category'] = 'filter_needed'

        rows.append(row)

    return pd.DataFrame(rows)


# ── display ───────────────────────────────────────────────

def summarize_D_results(D_df: pd.DataFrame, A_values: dict) -> dict:
    """Print and return summary of D-hat estimates."""

    print("=" * 90)
    print("D-hat ESTIMATES (effective-interval formulation)")
    print("=" * 90)

    header = (f"{'Exp':>3s}  {'GP':>3s}  "
              f"{'L1':>8s}  {'L2':>8s}  {'p_obs':>7s}  "
              f"{'base':>7s}  {'cat':>12s}  "
              + "  ".join(f"{'D_'+k:>8s}" for k in A_values))
    print(header)
    print("-" * len(header))

    for _, r in D_df.iterrows():
        d_vals = "  ".join(
            f"{r.get(f'D_{k}', np.nan):>8.5f}"
            if not np.isnan(r.get(f'D_{k}', np.nan))
            else f"{'---':>8s}"
            for k in A_values
        )
        bl = r.get('baseline_Median', np.nan)
        bl_str = f"{bl:>7.4f}" if not np.isnan(bl) else f"{'---':>7s}"

        print(f"{r['experiment']:>3}  {r['gp']:>3.0f}  "
              f"{r['L1']:>8.1f}  {r['L2']:>8.1f}  {r['p_obs']:>7.4f}  "
              f"{bl_str}  {r['category']:>12s}  {d_vals}")

    # Summary for filter_needed animals
    summary = {}
    filtered = D_df[D_df['category'] == 'filter_needed']
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: Recipients requiring additional filter (n={len(filtered)})")
    print(f"{'=' * 70}")

    for label in A_values:
        col = f'D_{label}'
        valid = filtered[filtered[col].notna() & (filtered[col] < 1.0)]
        if len(valid) > 0:
            s = {
                'n':      len(valid),
                'median': float(valid[col].median()),
                'Q1':     float(valid[col].quantile(0.25)),
                'Q3':     float(valid[col].quantile(0.75)),
                'min':    float(valid[col].min()),
                'max':    float(valid[col].max()),
            }
        else:
            s = {'n': 0}
        summary[label] = s
        print(f"\n  A = {A_values[label]:.2f} ({label}):")
        if s['n'] > 0:
            print(f"    n = {s['n']}")
            print(f"    D median = {s['median']:.6f}")
            print(f"    D IQR    = [{s['Q1']:.6f}, {s['Q3']:.6f}]")
            print(f"    D range  = [{s['min']:.6f}, {s['max']:.6f}]")
        else:
            print(f"    No valid D < 1 estimates.")

    # Per-experiment for median A
    print(f"\n  Per-experiment (Median A):")
    for exp in sorted(filtered['experiment'].unique()):
        sub = filtered[(filtered['experiment'] == exp) &
                       filtered['D_Median'].notna() &
                       (filtered['D_Median'] < 1.0)]
        if len(sub) > 0:
            print(f"    E{exp} (n={len(sub)}): "
                  f"median D = {sub['D_Median'].median():.6f}, "
                  f"IQR = [{sub['D_Median'].quantile(0.25):.6f}, "
                  f"{sub['D_Median'].quantile(0.75):.6f}]")

    return summary
