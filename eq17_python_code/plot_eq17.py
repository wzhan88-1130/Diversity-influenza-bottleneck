"""Calculate and validate the curves for Figure 3."""

from pathlib import Path
import argparse
import csv
import json
import statistics

import numpy as np
from vaccination_filter import (
    A0, B0, C0, TL0, D_GRID, LAMBDA0, PATHS, T_READOUT,
    lambda_of, mean_free_virions, params_for,
    representation_probabilities, validate_solver,
)

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=T_READOUT)
    parser.add_argument("--d", type=float, nargs="+", default=list(D_GRID),
                        help="filter values to sweep, each in (0, 1]")
    parser.add_argument("--points", type=int, default=601)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    return parser.parse_args()


def estimated_filter_range():
    """Summarise the per-animal estimates the swept grid is meant to span.

    Uses the median-infection-rate column for the recipients that need a
    filter, which is the same subset the manuscript summarises.
    """
    path = HERE.parent / "results" / "recipient_D_hat.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    values = sorted(
        float(r["D_Median"]) for r in rows
        if r["D_Median"].strip() and r["needs_filter_Median"].strip().lower() == "true"
    )
    if not values:
        return None
    return {"n": len(values), "min": values[0], "max": values[-1],
            "median": statistics.median(values)}


def main():
    args = parse_args()
    if args.time <= 0 or args.points < 10:
        raise ValueError("Use a positive observation time and at least 10 grid points.")
    ds = np.asarray(args.d, dtype=float)
    if np.any((ds <= 0.0) | (ds > 1.0)):
        raise ValueError("Every D_hat must lie in (0, 1].")
    ds = np.unique(ds)[::-1]          # list the weakest filter first

    checks = validate_solver()
    print("Numerical checks passed", flush=True)
    print(f"t = {args.time:g} day(s), lambda_0 = {LAMBDA0:.9f} per day", flush=True)
    mean_at_readout = mean_free_virions(A0, C0, B0, TL0, t=args.time)
    print(f"E[N(t)] = {mean_at_readout:.3f} per founder, so the survival-to-abundance "
          f"crossover is near D_hat = {1.0 / mean_at_readout:.4f}", flush=True)
    estimates = estimated_filter_range()
    if estimates is not None:
        print(f"per-animal estimates (n = {estimates['n']}): "
              f"{estimates['min']:.5f} to {estimates['max']:.4f}, "
              f"median {estimates['median']:.4f}", flush=True)

    # Knots where TL = t/n, so the eclipse kinks land exactly on the grid.
    lam_12h = lambda_of(A0, C0, B0, 0.5)
    knots = [lam_12h]
    for n in range(1, int(np.floor(args.time / TL0)) + 1):
        delay = args.time / n
        if delay >= TL0:
            knots.append(lambda_of(A0, C0, B0, delay))
    lam = np.unique(np.r_[np.linspace(0, LAMBDA0, args.points), knots])
    reduction = 100 * (1 - lam / LAMBDA0)

    curves = {}
    rows = []
    for path in PATHS:
        values = []
        for growth, red in zip(lam, reduction):
            a, c, b, tl = params_for(path, float(growth))
            probs = representation_probabilities(ds, a, c, b, tl, t=args.time)
            values.append(probs)
            for d, p in zip(ds, probs):
                rows.append(dict(parameter=path, reduction_pct=float(red),
                                 lambda_per_day=float(growth),
                                 D_hat=float(d), time_days=args.time,
                                 A=a, B=b, C=c, T_L_days=tl,
                                 representation=float(p)))
        curves[path] = np.asarray(values)
        print(f"Computed {path} path", flush=True)

    base = representation_probabilities(ds, A0, C0, B0, TL0, t=args.time)
    assert max(float(abs(v[-1] - base).max()) for v in curves.values()) < 1e-8
    assert all(v.min() >= -1e-10 and v.max() <= 1 + 1e-10 for v in curves.values())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "eq17_values.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(time_days=args.time, D_hat=ds.tolist(),
                    lambda_baseline=LAMBDA0, baseline_representation=base.tolist(),
                    mean_free_virions_at_readout=mean_at_readout,
                    abundance_crossover_D_hat=1.0 / mean_at_readout,
                    estimated_filter_range=estimates,
                    equation="1 - G(1 - D_hat, t)",
                    horizontal_axis="100 * (1 - lambda/lambda_0)",
                    panel_parameters=list(PATHS), validation=checks,
                    note="The continuous B path is an effective-burst approximation.")
    (args.output_dir / "eq17_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"\nBaseline kinetics at t = {args.time:g} day(s):", flush=True)
    for d, value in zip(ds, base):
        print(f"   D_hat = {d:<7g} P = {float(value):.6f}", flush=True)


if __name__ == "__main__":
    main()
