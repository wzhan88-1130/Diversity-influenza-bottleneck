"""Summarize daily titers and quantify the shared-measurement artifact.

The day-1 titer also enters the growth estimate with a negative sign.
Simulate assay error to assess the correlation induced by that shared term.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

DATA = Path("data/pbio.3003352.s007.xlsx")
SHEET = "SupFig_1B"

# log10 assay error, the central value used throughout Appendix C.
SIGMA = 0.25


def load_inoculated():
    """Daily log10 titers for the inoculated (donor) animals."""
    m = pd.read_excel(DATA, sheet_name=SHEET)
    return m[m.type == "Inoculated"].sort_values(
        ["experiment", "animal.number", "dpi"])


def per_animal_table(ino):
    """Peak day, number of consecutively rising days, and the two-point lambda."""
    rows = []
    for (exp, gp), g in ino.groupby(["experiment", "animal.number"]):
        v = g.set_index("dpi")["titer"]
        days = sorted(v.index)

        peak_day = int(v.idxmax())

        # Consecutive rising days starting from the first sampled day.
        r, d = 1, days[0]
        while (d + 1) in v.index and v[d + 1] > v[d]:
            r += 1
            d += 1

        lam = (np.log(10) * (v[2] - v[1])
               if (1 in v.index and 2 in v.index) else np.nan)

        rows.append({
            "experiment": int(exp), "animal": int(gp),
            "d1": v.get(1, np.nan), "d2": v.get(2, np.nan),
            "peak_day": peak_day, "rising_days": r, "lambda": lam,
        })
    return pd.DataFrame(rows)


def noise_artifact(d, sigmas=(0.15, SIGMA, 0.35), n_reps=20000, seed=3):
    """
    Separate the mechanical part of corr(lambda, day-1 titer) from the signal.

    Lambda is ln10 * (y2 - y1), so y1 enters it with a negative sign.  Writing
    y1 = m1 + e1 and y2 = m2 + e2 for true log titers and independent assay
    errors of sd sigma,

        cov(lambda, y1) = ln10 * [cov(m2, m1) - var(m1) - sigma^2],

    and the -ln10 * sigma^2 term is present whether or not the growth rate
    varies across animals.  Expressed as a correlation against the observed
    spreads it is the share of the observed r that assay error alone supplies.

    The simulation is the matching null: every animal shares one true lambda
    and differs only in where its trajectory sits on day 1, so the true growth
    rate is uncorrelated with the true day-1 titer by construction and any
    correlation that appears is assay error.  The true day-1 spread is set so
    the simulated observed spread reproduces the observed one.  The null also
    predicts the lambda spread, which is a second check on it.
    """
    rng = np.random.default_rng(seed)
    ln10 = np.log(10)
    y1, lam = d["d1"].to_numpy(), d["lambda"].to_numpy()
    n = len(y1)
    sd_y1, sd_lam = y1.std(ddof=1), lam.std(ddof=1)
    cov_obs = np.cov(lam, y1, ddof=1)[0, 1]
    r_obs = cov_obs / (sd_lam * sd_y1)

    rows = []
    for sigma in sigmas:
        cov_art = -ln10 * sigma ** 2
        var_m1 = max(sd_y1 ** 2 - sigma ** 2, 1e-12)

        m1 = rng.normal(0.0, np.sqrt(var_m1), size=(n_reps, n))
        m2 = m1 + 1.0                      # shared true lambda; the level cancels
        e = rng.normal(0.0, sigma, size=(n_reps, n, 2))
        s1, s2 = m1 + e[:, :, 0], m2 + e[:, :, 1]
        sl = ln10 * (s2 - s1)
        s1c, slc = s1 - s1.mean(1, keepdims=True), sl - sl.mean(1, keepdims=True)
        r_null = ((s1c * slc).sum(1)
                  / np.sqrt((s1c ** 2).sum(1) * (slc ** 2).sum(1)))

        rows.append({
            "sigma": sigma,
            "r_observed": r_obs,
            "cov_artifact_share_pct": 100 * cov_art / cov_obs,
            "r_null_median": float(np.median(r_null)),
            "r_null_q025": float(np.quantile(r_null, 0.025)),
            "r_null_q975": float(np.quantile(r_null, 0.975)),
            "sd_lambda_null": float(sl.std(axis=1, ddof=1).mean()),
            "sd_lambda_observed": sd_lam,
            "frac_null_below_r_obs": float((r_null <= r_obs).mean()),
        })
    return pd.DataFrame(rows)


def write_csv(df, path):
    """
    Write one result file, reporting a lock rather than raising on the spot.

    Excel takes an exclusive lock on anything it has open, including these
    output files, and a lock on the first write would otherwise skip the ones
    after it and leave them stale without saying so.  Returns the path on
    failure so run() can raise once it has attempted them all.
    """
    try:
        df.to_csv(path, index=False)
        print(f"wrote {path}")
        return None
    except PermissionError:
        print(f"COULD NOT WRITE {path}: it is open in another program "
              f"(Excel locks it).  Close it and rerun.")
        return path


def run():
    ino = load_inoculated()
    df = per_animal_table(ino)

    print("=" * 78)
    print("1. Where does the titer peak?")
    print("=" * 78)
    counts = df.peak_day.value_counts().sort_index()
    for day, n in counts.items():
        print(f"  peak on day {day}: {n} of {len(df)} animals")
    print(f"  animals still rising past day 2: "
          f"{(df.rising_days >= 3).sum()} of {len(df)}")
    print()
    print("  So days 1 and 2 bracket the only rising interval, and a third")
    print("  point on the exponential phase does not exist in these data.")

    print()
    print("=" * 78)
    print("2. Does lambda track the sampling time rather than the growth rate?")
    print("=" * 78)
    d = df.dropna(subset=["lambda", "d1", "d2"])
    for col, label in [("d1", "day-1"), ("d2", "day-2")]:
        r, p = stats.pearsonr(d[col], d["lambda"])
        print(f"  corr(lambda, {label} titer)  r = {r:+.3f}   "
              f"p = {p:.2g}   R^2 = {r**2:.2f}")

    print()
    for col, label in [("d1", "day-1 log10 titer"), ("d2", "day-2 log10 titer"),
                       ("lambda", "lambda (per day)")]:
        s = d[col]
        print(f"  {label:<22s} mean {s.mean():6.2f}   sd {s.std():5.2f}   "
              f"range {s.min():5.2f} to {s.max():5.2f}")

    print()
    print("  Extremes, sorted by lambda:")
    e = d.sort_values("lambda")
    print(e[["animal", "d1", "d2", "lambda"]].iloc[[0, 1, -2, -1]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("  The two slowest animals have the two highest day-1 titers, which")
    print("  is what being sampled at the peak looks like, not slow growth.")

    print()
    print("=" * 78)
    print("3. How much of that correlation is assay error alone?")
    print("=" * 78)
    art = noise_artifact(d)
    print(f"{'sigma':>6} {'artifact share':>15} {'null r (median)':>16}"
          f" {'null 95% of r':>20} {'null sd(lambda)':>16}")
    for _, a in art.iterrows():
        rng95 = f"[{a.r_null_q025:+.2f}, {a.r_null_q975:+.2f}]"
        print(f"{a.sigma:>6.2f} {a.cov_artifact_share_pct:>14.0f}%"
              f" {a.r_null_median:>+16.2f} {rng95:>20}"
              f" {a.sd_lambda_null:>16.2f}")
    print()
    print(f"  observed r = {art.r_observed.iloc[0]:+.2f},"
          f" observed sd(lambda) = {art.sd_lambda_observed.iloc[0]:.2f} per day")
    central = art.loc[art.sigma == SIGMA].iloc[0]
    print(f"  at the central sigma = {SIGMA}, null reps at or below the "
          f"observed r: {100 * central.frac_null_below_r_obs:.1f}%")
    print()
    print("  Assay error supplies part of the correlation but cannot supply all")
    print("  of it, and it underpredicts the lambda spread badly.  What is left")
    print("  after the artifact is removed is the part claim 2 rests on.")

    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)
    print()
    blocked = [write_csv(df, out / "titer_window_diagnostics.csv"),
               write_csv(art, out / "titer_window_noise_artifact.csv")]
    blocked = [b for b in blocked if b is not None]
    if blocked:
        raise PermissionError(
            "could not write: " + ", ".join(str(b) for b in blocked))


if __name__ == "__main__":
    run()
