"""Separate observation time from filtering at half the baseline growth rate.

Run with
    python compare_filter_and_time.py

Both effects lower representation, but they do so for different reasons, and
the readout time changes which filter strengths matter. Holding the growth
rate fixed at a 50% reduction, this prints representation at one and two days
across the swept filter grid, together with the B/A ratio.

That ratio is the diagnostic. At D_hat = 1 the quantity is P(N(t) > 0), a
survival probability, and the B path wins because its founder is likeliest to
infect a cell before being cleared. As D_hat falls the quantity approaches
D_hat * E[N(t)], a mean abundance, and the B path loses because each infection
yields a smaller burst. The crossing moves with the readout: E[N] grows from
about 4 at one day to about 48 at two, so the ordering flips a decade lower in
D_hat at the later readout.

The script writes a portable CSV to the results directory beside this file.
Use --output-dir to choose another destination.
"""

import argparse
import csv
from pathlib import Path

from vaccination_filter import (
    D_GRID,
    LAMBDA0,
    mean_free_virions,
    params_for,
    representation_probabilities,
)

COMPARED_PATHS = ("A", "B", "C")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, nargs="+", default=list(D_GRID),
                        help="filter values to compare, each in (0, 1]")
    parser.add_argument("--times", type=float, nargs="+", default=[1.0, 2.0],
                        help="observation times in days")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ds = sorted({float(d) for d in args.d}, reverse=True)
    if any(d <= 0.0 or d > 1.0 for d in ds):
        raise ValueError("Every D_hat must lie in (0, 1].")
    times = sorted({float(t) for t in args.times})
    if any(t <= 0.0 for t in times):
        raise ValueError("Observation times must be positive.")

    target = 0.5 * LAMBDA0
    rows = []
    print(f"Growth rate = {target:.9f} per day, a 50% reduction from baseline")
    print()

    for time in times:
        means = {p: mean_free_virions(*params_for(p, target), t=time)
                 for p in COMPARED_PATHS}
        print(f"  t = {time:g} day(s)   mean free virions per founder: "
              + ", ".join(f"{p} {means[p]:.3f}" for p in COMPARED_PATHS))
        header = "".join(f"{p + ' path':>14}" for p in COMPARED_PATHS)
        print(f"  {'D_hat':>10}{header}{'B/A':>10}")
        for d in ds:
            values = {}
            for path in COMPARED_PATHS:
                a, c, b, tl = params_for(path, target)
                probability = float(representation_probabilities(
                    d, a, c, b, tl, t=time))
                values[path] = probability
                rows.append({
                    "time_days": time,
                    "D_hat": d,
                    "path": path,
                    "lambda_per_day": target,
                    "lambda_reduction_percent": 50.0,
                    "A": a,
                    "B": b,
                    "C": c,
                    "T_L_days": tl,
                    "representation_probability": probability,
                    "mean_free_virions_before_filter": means[path],
                })
            ratio = values["B"] / values["A"]
            flag = "  B ahead" if ratio > 1.0 else "  A ahead"
            cells = "".join(f"{values[p]:14.9f}" for p in COMPARED_PATHS)
            print(f"  {d:10g}{cells}{ratio:10.4f}{flag}")
        limit = means["B"] / means["A"]
        print(f"  {'D_hat -> 0':>10}{'':42}{limit:10.4f}"
              f"   the ratio of mean abundances")
        print()

    for row in rows:
        same = [r for r in rows
                if r["path"] == row["path"] and r["D_hat"] == row["D_hat"]]
        reference = min(same, key=lambda r: r["time_days"])
        row["representation_relative_to_earliest_time"] = (
            row["representation_probability"]
            / reference["representation_probability"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "filter_and_time_comparison.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
