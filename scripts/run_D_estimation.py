#!/usr/bin/env python3
"""
Driver for the per-animal D-hat estimation reported in Section 4.3 of
the manuscript (Tables tab:Dhat-summary and tab:Dhat-full).

Pipeline
--------
1. Load per-recipient L1, L2, p_obs from results/recipient_L1_L2.csv,
   regenerating from data/pbio.3003352.s007.xlsx if the cache is absent.
2. Print the growth-only baseline 1 - G(0, 1) at the three A quartiles
   (Q1, Median, Q3 from the stability-filtered inferred infection rates).
3. For each recipient, solve G(1 - D, Delta_t) = 1 - p_obs by bisection
   at each of the three A values to obtain D_Q1, D_Median, D_Q3.
4. Print the per-animal table and the per-quartile summaries.

G(x, t) is evaluated by the analytical method-of-steps recursion
(Eq. eq:reconstruct_from_steps_main, Appendix A), provided by
src.inference.D_estimation.G_eq_all_steps. No JiTCDDE compilation is
triggered at any point in the pipeline.

Usage
-----
    python scripts/run_D_estimation.py

Reads
-----
    data/pbio.3003352.s007.xlsx
    results/recipient_L1_L2.csv   (cache; regenerated if missing)

Writes
------
    results/recipient_D_hat.csv
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.analysis.recipient_diversity import (
    load_diversity_data,
    compute_L1_L2,
)
from src.inference.D_estimation import (
    compute_D_for_recipients,
    summarize_D_results,
    growth_only_survival,
)

# ── Parameters from Section 3 ─────────────────────────────
TL = 0.25     # eclipse period (days)
B  = 10       # burst size (PFU/cell)
C  = 4.8      # clearance rate (day^{-1})

# Infection-rate quartiles (Section 3.2.4)
A_VALUES = {
    'Q1':     1.1374,
    'Median': 1.6964,
    'Q3':     2.4014,
}

DATA_FILE   = PROJECT_ROOT / "data" / "pbio.3003352.s007.xlsx"
L1L2_FILE   = PROJECT_ROOT / "results" / "recipient_L1_L2.csv"
OUT_FILE    = PROJECT_ROOT / "results" / "recipient_D_hat.csv"


def main():
    # ── Load L1/L2 data (generate if needed) ──────────────
    if L1L2_FILE.exists():
        print(f"Loading pre-computed L1/L2 from {L1L2_FILE} ...")
        L1_L2 = pd.read_csv(L1L2_FILE)
    else:
        print(f"Computing L1/L2 from {DATA_FILE} ...")
        div_df = load_diversity_data(DATA_FILE)
        L1_L2 = compute_L1_L2(div_df)
        L1_L2.to_csv(L1L2_FILE, index=False, float_format='%.6f')
        print(f"  Saved to {L1L2_FILE}")

    print(f"  {len(L1_L2)} recipient animals loaded.\n")

    # ── Show growth-only baselines ────────────────────────
    print("=" * 70)
    print("GROWTH-ONLY SURVIVAL BASELINE: 1 - G(0, Δt=1)")
    print("=" * 70)
    for label, A_val in A_VALUES.items():
        bl = growth_only_survival(delta_t=1.0, A=A_val, C=C, TL=TL, B=B)
        print(f"  A = {A_val:.4f} ({label:>6s}):  1 - G(0, 1) = {bl:.6f}")
    print()

    # ── Compute D-hat ─────────────────────────────────────
    D_df = compute_D_for_recipients(
        L1_L2_df=L1_L2,
        A_values=A_VALUES,
        C=C, TL=TL, B=B,
    )

    # ── Display results ───────────────────────────────────
    summary = summarize_D_results(D_df, A_VALUES)

    # ── Save ──────────────────────────────────────────────
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    D_df.to_csv(OUT_FILE, index=False, float_format='%.6f')
    print(f"\n[Saved to {OUT_FILE}]")

    return D_df, summary


if __name__ == "__main__":
    D_df, summary = main()
