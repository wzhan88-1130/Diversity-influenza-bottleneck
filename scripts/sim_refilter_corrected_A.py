"""Repeat the recipient filtering analysis with a model-based correction to A.

Compare the original calculation, a correction for saturation bias, and
the corrected calculation with a growth-only Hill-ratio threshold.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import PchipInterpolator

from src.models.viral_growth import G_eq_all_steps
from src.inference.D_estimation import solve_D
from scripts.sim_check_A_recovery import (
    lambda_from_A, A_from_lambda, calibrate_K, simulate_trajectory,
    sample_log10, C_FIX, TL_FIX, B_FIX,
)
from scripts.sim_check_hill_estimator import simulate_free_virions, hill1


# 1. the lambda bias curve, and its inverse

def build_lambda_bias_curve(A_grid=None, t1=1.0, t2=2.0):
    """
    For a grid of true A, compute the lambda a two-point day-1/day-2 estimate
    would report off a trajectory calibrated to peak at day 2.

    Returns (lambda_true, lambda_hat) arrays, sorted by lambda_hat.
    """
    if A_grid is None:
        A_grid = np.geomspace(0.9, 5.5, 30)

    lam_true, lam_hat = [], []
    for A in A_grid:
        lt = lambda_from_A(A)
        if not np.isfinite(lt) or lt <= 0:
            continue
        times, phi = simulate_trajectory(A, K=calibrate_K(A))
        peak = float(times[int(np.argmax(phi))])
        # Keep only where the K calibration actually converged on a day-2 peak.
        # Outside that range the two-point estimate is no longer monotone in A
        # and the curve cannot be inverted.
        if abs(peak - 2.0) > 0.02:
            continue
        y1 = sample_log10(times, phi, t1)
        y2 = sample_log10(times, phi, t2)
        lam_true.append(lt)
        lam_hat.append(np.log(10) * (y2 - y1))

    lam_true = np.asarray(lam_true)
    lam_hat = np.asarray(lam_hat)
    order = np.argsort(lam_hat)
    lam_true, lam_hat = lam_true[order], lam_hat[order]

    # Enforce strict monotonicity so the inverse is well defined.
    keep = np.r_[True, np.diff(lam_hat) > 1e-6]
    lam_true, lam_hat = lam_true[keep], lam_hat[keep]
    if np.any(np.diff(lam_true) <= 0):
        raise RuntimeError("lambda_true is not increasing along the curve")
    return lam_true, lam_hat


def make_debias(lam_true, lam_hat):
    """Monotone interpolator mapping an observed lambda back to the true one."""
    f = PchipInterpolator(lam_hat, lam_true, extrapolate=False)
    lo, hi = float(lam_hat[0]), float(lam_hat[-1])

    def debias(lh):
        if not (lo <= lh <= hi):
            raise ValueError(
                f"observed lambda {lh:.3f} is outside the curve's valid range "
                f"[{lo:.3f}, {hi:.3f}]; extend the A grid or report it as "
                "uncorrectable"
            )
        # The bias is downward by construction, so never return less.
        return max(float(f(lh)), float(lh))

    return debias, (lo, hi)


# 2. growth-only Hill ratio at a given A

def growth_only_hill_ratio(A, L1=400, n_reps=300, dt=1.0, seed=3):
    """
    The contraction ratio an animal with NO filter would show, measured the way
    the pipeline measures it.  This is the correct classification threshold,
    since the observable is a Hill ratio rather than a survival probability.
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_reps):
        n_free, _ = simulate_free_virions(L1, A, C_FIX, TL_FIX, B_FIX, dt, rng)
        vals.append(hill1(n_free) / L1)
    return float(np.mean(vals))


# 3. per-animal rerun

def classify(p_obs, threshold):
    if p_obs >= 1.0:
        return "no_contraction"
    return "growth_only" if p_obs >= threshold else "filter_needed"


def run():
    root = Path("results")
    rec = pd.read_csv(root / "recipient_L1_L2.csv")
    rec = rec[rec.p_obs < 5.0].copy()          # drop the GP14 expansion outlier

    lam_true, lam_hat = build_lambda_bias_curve()
    debias, (lo, hi) = make_debias(lam_true, lam_hat)
    print(f"bias curve valid for observed lambda in [{lo:.3f}, {hi:.3f}] "
          f"({len(lam_hat)} grid points)\n")

    # The manuscript's three A quantiles, and the lambda each implies.
    A_obs = {"Q1": 1.1374, "Median": 1.6964, "Q3": 2.4014}

    print("=" * 96)
    print("A quantiles before and after de-biasing")
    print("=" * 96)
    print(f"{'quantile':>8}  {'A_obs':>7}  {'lam_obs':>8}  {'lam_true':>9}  "
          f"{'A_corr':>8}  {'x':>5}  {'base_obs':>9}  {'base_corr':>10}  "
          f"{'hill_obs':>9}  {'hill_corr':>10}")

    settings = {}
    for label, A in A_obs.items():
        lam_o = lambda_from_A(A)
        lam_t = debias(lam_o)
        A_corr = A_from_lambda(lam_t)

        base_o = 1.0 - float(G_eq_all_steps(x=0.0, t=1.0, A=A,
                                            C=C_FIX, TL=TL_FIX, B=B_FIX))
        base_c = 1.0 - float(G_eq_all_steps(x=0.0, t=1.0, A=A_corr,
                                            C=C_FIX, TL=TL_FIX, B=B_FIX))
        hill_o = growth_only_hill_ratio(A)
        hill_c = growth_only_hill_ratio(A_corr)

        settings[label] = {"A_obs": A, "A_corr": A_corr,
                           "base_obs": base_o, "base_corr": base_c,
                           "hill_obs": hill_o, "hill_corr": hill_c}

        print(f"{label:>8}  {A:7.4f}  {lam_o:8.3f}  {lam_t:9.3f}  "
              f"{A_corr:8.4f}  {A_corr/A:5.2f}  {base_o:9.4f}  {base_c:10.4f}  "
              f"{hill_o:9.4f}  {hill_c:10.4f}")

    # Three scenarios, all judged at the median A.
    med = settings["Median"]
    scenarios = {
        "original":    (med["A_obs"],  med["base_obs"]),
        "A-corrected": (med["A_corr"], med["base_corr"]),
        "both":        (med["A_corr"], med["hill_corr"]),
    }

    rows = []
    for _, r in rec.iterrows():
        row = {"experiment": int(r.experiment), "gp": int(r.gp),
               "p_obs": r.p_obs}
        for name, (A_use, thr) in scenarios.items():
            cat = classify(r.p_obs, thr)
            if cat == "filter_needed":
                D, _, _ = solve_D(p_obs=r.p_obs, delta_t=r.delta_t,
                                  A=A_use, C=C_FIX, TL=TL_FIX, B=B_FIX)
            else:
                D = 1.0
            row[f"cat_{name}"] = cat
            row[f"D_{name}"] = D
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(root / "refilter_corrected_A.csv", index=False)

    print()
    print("=" * 96)
    print("classification counts (n = 23, GP14 excluded)")
    print("=" * 96)
    print(f"{'scenario':>12}  {'threshold':>10}  {'filter':>7}  "
          f"{'growth':>7}  {'none':>6}  {'median D (filter animals)':>26}")
    for name, (A_use, thr) in scenarios.items():
        sub = df[df[f"cat_{name}"] == "filter_needed"]
        counts = df[f"cat_{name}"].value_counts()
        print(f"{name:>12}  {thr:10.4f}  "
              f"{counts.get('filter_needed', 0):7d}  "
              f"{counts.get('growth_only', 0):7d}  "
              f"{counts.get('no_contraction', 0):6d}  "
              f"{sub[f'D_{name}'].median():26.5f}")

    print()
    print("=" * 96)
    print("per-experiment median D-hat among filter-needed animals")
    print("=" * 96)
    print(f"{'exp':>4}  " + "  ".join(f"{n:>14}" for n in scenarios))
    for exp in sorted(df.experiment.unique()):
        cells = []
        for name in scenarios:
            sub = df[(df.experiment == exp) & (df[f"cat_{name}"] == "filter_needed")]
            cells.append(f"{sub[f'D_{name}'].median():14.5f}" if len(sub)
                         else f"{'--':>14}")
        print(f"E{exp:<3}  " + "  ".join(cells))

    print()
    print("=" * 96)
    print("animals whose classification changes")
    print("=" * 96)
    moved = df[(df.cat_original != df.cat_both)]
    if len(moved):
        print(moved[["experiment", "gp", "p_obs", "cat_original", "cat_both",
                     "D_original", "D_both"]].to_string(index=False))
    else:
        print("none")

    print()
    print(f"wrote {root / 'refilter_corrected_A.csv'}")


if __name__ == "__main__":
    run()
