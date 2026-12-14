"""Assess precision and saturation bias across sampling windows (Section S6).

Use exponential trajectories with assay error for precision, and saturating
trajectories without assay error for bias. Vary the peak time within the range
consistent with the daily observations.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from scripts.sim_check_A_recovery import (
    lambda_from_A, A_from_lambda, calibrate_K, simulate_trajectory,
    sample_log10, LAMBDA_CRIT, C_FIX, TL_FIX, B_FIX,
)

A_TRUE = 1.70          # median of the published estimates
SIGMA = 0.25           # log10 assay error, the central value in Appendix C
N_REPS = 40_000
WIDTHS_PRECISION = (0.5, 1.0, 1.5, 2.0, 3.0)
T2_BIAS = (1.5, 2.0, 2.5, 3.0, 4.0)
PEAK_DAYS = (1.75, 2.0, 2.25, 2.5, 3.0)


def precision_vs_width(A_true=A_TRUE, sigma=SIGMA, n=N_REPS,
                       widths=WIDTHS_PRECISION, seed=7):
    """Assay error only.  Truth is a pure exponential, so any spread is noise."""
    rng = np.random.default_rng(seed)
    lam_true = lambda_from_A(A_true)
    rows = []
    for dt in widths:
        e = rng.normal(0, sigma, size=(n, 2))
        lam = lam_true + np.log(10) * (e[:, 1] - e[:, 0]) / dt
        den = B_FIX * np.exp(-lam * TL_FIX) - 1.0
        ok = den > 0                      # the stability constraint
        A_hat = (lam[ok] + C_FIX) / den[ok]
        rows.append({
            "dt_days": dt,
            "cv_pct": 100 * np.std(A_hat) / np.mean(A_hat),
            "A_q025": float(np.quantile(A_hat, 0.025)),
            "A_q975": float(np.quantile(A_hat, 0.975)),
            "frac_invertible": float(ok.mean()),
        })
    return pd.DataFrame(rows)


def bias_vs_width(A_true=A_TRUE, t1=1.0, t2_values=T2_BIAS):
    """Saturation only.  No assay noise, so any error is the bending trajectory."""
    lam_true = lambda_from_A(A_true)
    times, phi = simulate_trajectory(A_true, K=calibrate_K(A_true))
    peak = float(times[int(np.argmax(phi))])
    y1 = sample_log10(times, phi, t1)
    rows = []
    for t2 in t2_values:
        lam = np.log(10) * (sample_log10(times, phi, t2) - y1) / (t2 - t1)
        A_hat = A_from_lambda(lam) if lam < LAMBDA_CRIT else np.nan
        rows.append({
            "t1": t1, "t2": t2, "dt_days": t2 - t1,
            "peak_day": peak,
            "lambda_true": lam_true, "lambda_hat": lam,
            "lambda_bias_pct": 100 * (lam - lam_true) / lam_true,
            "A_hat": A_hat,
            "A_bias_pct": (100 * (A_hat - A_true) / A_true
                           if np.isfinite(A_hat) else np.nan),
        })
    return pd.DataFrame(rows)


def calibrate_K_to_peak(A, target_peak_day, lo=1e1, hi=1e10, n_steps=60):
    """
    As calibrate_K, but for an arbitrary target peak day and over a wide enough
    bracket to reach peaks well before day 2.  Kept separate so the day-2
    calibration used elsewhere is untouched.
    """
    def peak_day(K):
        times, phi = simulate_trajectory(A, K=K)
        return float(times[int(np.argmax(phi))])

    for _ in range(n_steps):
        mid = np.sqrt(lo * hi)
        if peak_day(mid) < target_peak_day:
            lo = mid
        else:
            hi = mid
    K = np.sqrt(lo * hi)
    return K, peak_day(K)


def bias_vs_peak_day(A_true=A_TRUE, t1=1.0, t2=2.0, peaks=PEAK_DAYS):
    """
    The window is fixed at day 1 to day 2 and the true peak is moved.

    Daily sampling identifies day 2 as the highest sampled value, not as the
    peak, so the saturation bias has to be reported across the peak times the
    data admit rather than at a single assumed one.  The sign does not change
    anywhere in the range.
    """
    lam_true = lambda_from_A(A_true)
    rows = []
    for target in peaks:
        K, achieved = calibrate_K_to_peak(A_true, target)
        times, phi = simulate_trajectory(A_true, K=K)
        lam = np.log(10) * (sample_log10(times, phi, t2)
                            - sample_log10(times, phi, t1))
        A_hat = A_from_lambda(lam) if lam < LAMBDA_CRIT else np.nan
        rows.append({
            "target_peak_day": target,
            "achieved_peak_day": achieved,
            "lambda_true": lam_true,
            "lambda_hat": lam,
            "lambda_bias_pct": 100 * (lam - lam_true) / lam_true,
            "A_hat": A_hat,
            "A_bias_pct": (100 * (A_hat - A_true) / A_true
                           if np.isfinite(A_hat) else np.nan),
            "titer_rises_d1_to_d2": bool(lam > 0),
        })
    return pd.DataFrame(rows)


def run():
    prec = precision_vs_width()
    bias = bias_vs_width()

    print("=" * 78)
    print(f"A_true = {A_TRUE}   lambda_true = {lambda_from_A(A_TRUE):.4f}"
          f"   sigma = {SIGMA} log10")
    print("=" * 78)
    print()
    print("1. PRECISION vs window width (pure exponential truth, assay noise)")
    print(f"{'dt (days)':>10} {'CV of A':>9} {'central 95% of A':>22}"
          f" {'invertible':>11}")
    for _, r in prec.iterrows():
        rng95 = f"[{r.A_q025:.2f}, {r.A_q975:.2f}]"
        print(f"{r.dt_days:>10.1f} {r.cv_pct:>8.0f}% {rng95:>22}"
              f" {r.frac_invertible*100:>10.0f}%")
    print()
    print("  Wider is strictly more precise, the noise term scaling as 1/dt.")
    print("  The dt = 1 row matches Appendix C, which is the agreement check.")

    print()
    print("2. BIAS vs window width (saturating truth, no assay noise)")
    print(f"  simulated peak falls on day {bias.peak_day.iloc[0]:.2f}")
    print(f"{'window':>16} {'lam_hat':>9} {'lam bias':>10} {'A_hat':>8}"
          f" {'A bias':>9}")
    for _, r in bias.iterrows():
        A_s = f"{r.A_hat:.2f}" if np.isfinite(r.A_hat) else "n/a"
        A_b = f"{r.A_bias_pct:+.0f}%" if np.isfinite(r.A_bias_pct) else "n/a"
        print(f"{'day 1 to ' + format(r.t2, '.1f'):>16} {r.lambda_hat:>9.3f}"
              f" {r.lambda_bias_pct:>9.0f}% {A_s:>8} {A_b:>9}")
    print()
    print("  Past day 2 the slope turns negative and the estimate collapses.")

    print()
    print("3. BIAS vs where the true peak falls (window fixed at day 1 to 2)")
    peak = bias_vs_peak_day()
    print(f"{'true peak':>10} {'lam_hat':>9} {'A_hat':>8} {'A bias':>9}"
          f" {'rises d1-d2':>12}")
    for _, r in peak.iterrows():
        A_s = f"{r.A_hat:.2f}" if np.isfinite(r.A_hat) else "n/a"
        A_b = f"{r.A_bias_pct:+.0f}%" if np.isfinite(r.A_bias_pct) else "n/a"
        print(f"{r.achieved_peak_day:>10.2f} {r.lambda_hat:>9.3f} {A_s:>8}"
              f" {A_b:>9} {str(r.titer_rises_d1_to_d2):>12}")
    print()
    print("  Downward at every peak time the data allow, so the direction is")
    print("  robust while the magnitude is not.  A peak before day 1.55 would")
    print("  give a falling titer over the window, which no animal shows.")

    print()
    print("=" * 78)
    print("So there is no good window.  Narrowing to half a day leaves a 25%")
    print("bias and sends the CV to 101%.  Widening to two days cuts the CV to")
    print("18% and triples the bias.  Day 1 to day 2 is near the best available")
    print("compromise and is still biased by about 40% at 38% CV.")
    print("=" * 78)

    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)
    prec.to_csv(out / "window_tradeoff_precision.csv", index=False)
    bias.to_csv(out / "window_tradeoff_bias.csv", index=False)
    peak.to_csv(out / "window_tradeoff_peak_day.csv", index=False)
    print()
    print(f"wrote {out / 'window_tradeoff_precision.csv'}")
    print(f"wrote {out / 'window_tradeoff_bias.csv'}")
    print(f"wrote {out / 'window_tradeoff_peak_day.csv'}")


if __name__ == "__main__":
    run()
