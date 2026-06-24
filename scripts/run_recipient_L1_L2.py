#!/usr/bin/env python3
"""
Section 4.1, Step 2:  Compute L1, L2, p_obs for each recipient animal.

Usage:
    python scripts/run_recipient_L1_L2.py

Reads:
    data/pbio.3003352.s007.xlsx   (Holmes et al. supplementary data)

Writes:
    results/recipient_L1_L2.csv
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.recipient_diversity import (
    load_diversity_data,
    compute_L1_L2,
    summarize_L1_L2,
)

DATA_FILE = PROJECT_ROOT / "data" / "pbio.3003352.s007.xlsx"
OUT_FILE  = PROJECT_ROOT / "results" / "recipient_L1_L2.csv"


def main():
    # ── Load and parse ────────────────────────────────────
    print(f"Loading data from {DATA_FILE} ...")
    div_df = load_diversity_data(DATA_FILE)

    n_inoc = (div_df['type'] == 'Inoculated').sum()
    n_expo = (div_df['type'] == 'Exposed').sum()
    print(f"  Samples loaded: {len(div_df)}  "
          f"(Inoculated: {n_inoc}, Exposed: {n_expo})")
    print(f"  Experiments: {sorted(div_df['experiment'].unique())}")

    # ── Compute L1, L2, p_obs ─────────────────────────────
    result = compute_L1_L2(div_df)
    print(f"\n  Recipients with >= 2 positive days: {len(result)}\n")

    # ── Display summary ───────────────────────────────────
    summary = summarize_L1_L2(result)

    # ── Save ──────────────────────────────────────────────
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_FILE, index=False, float_format='%.6f')
    print(f"\n[Saved to {OUT_FILE}]")

    return result, summary


if __name__ == "__main__":
    result, summary = main()
