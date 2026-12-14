"""
A batch confound in the E1 diversity measurements.

This started as an attempt to estimate the founding population size and ended
somewhere else. Six E1 recipients show higher effective barcode diversity at
their first sampling day than their own donors show on any day, which
transmission cannot produce. This script documents what that turns out to be.

What it establishes, by measurement:

  1. Sequencing depth is matched across the study at about 1e5 reads, so depth
     does not explain the difference.
  2. The anomalous recipient samples resemble the INOCULUM STOCK more closely
     than they resemble their own donors.
  3. Every such sample sits on sequencing lane 1, and lane 1's exposed-animal
     samples are far more stock-like (median Bray-Curtis 0.53 to the stock)
     than those on any other lane (0.94 to 0.98).
  4. For every E1 recipient, lane 1 carries exactly one sample, and for seven
     of eight it is the FIRST sampling day, the one that supplies L1. The
     second sampling day, which supplies L2, is on lane 2.
  5. The exception is GP14, where lane 1 carries the second day instead. GP14
     is the one animal reported as an expansion outlier.

So for E1, sequencing lane is confounded with sampling day, and the direction
of the resulting artefact tracks the lane assignment exactly.

What it does NOT establish is the cause. Contamination with inoculum material,
index hopping, or a difference in library preparation or filtering on that lane
would all produce this pattern, and these files cannot distinguish them.

Run from the project root:

    python -m scripts.lane_confound
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from src.utils.holmes_deposit import barcode_analysis_dir

HOLMES = barcode_analysis_dir()
COUNTS = HOLMES / "barcode_info" / "all_barcode_count.table.txt"
STOCKS = HOLMES / "barcode_info" / "stocks.all_barcode_count.table.txt"
KEY = HOLMES / "sample_key.txt"
STOCK_COL = "Pan99-NA-BC-P1-Stock"


def load():
    ct = pd.read_csv(COUNTS, sep="\t", index_col=0)
    sc = pd.read_csv(STOCKS, sep="\t", index_col=0)
    idx = sorted(set(ct.index) | set(sc.index))
    ct, sc = ct.reindex(idx).fillna(0), sc.reindex(idx).fillna(0)
    stock = (sc[STOCK_COL] / sc[STOCK_COL].sum()).values
    rel = ct / ct.sum(axis=0)
    key = pd.read_csv(KEY, sep="\t")
    key["depth"] = [float(ct[s].sum()) if s in ct.columns else np.nan
                    for s in key.sample_name]
    key["bc_stock"] = [float(np.abs(rel[s].values - stock).sum() / 2)
                       if s in rel.columns else np.nan for s in key.sample_name]
    key["day"] = key.absolute_day.str.extract(r"D(\d+)").astype(float)
    key["gp"] = key.unique_animal_ID.str.extract(r"GP(\d+)").astype(float)
    return key.dropna(subset=["bc_stock"])


def run():
    key = load()

    print("=" * 78)
    print("1. sequencing depth is matched, so it is not the explanation")
    print("=" * 78)
    print(key.groupby("lane_num").depth.agg(["size", "median"]).round(0).to_string())

    print()
    print("=" * 78)
    print("2. similarity to the inoculum stock, by lane and animal type")
    print("   (Bray-Curtis; lower means more like the inoculum)")
    print("=" * 78)
    piv = key.pivot_table(index="lane_num", columns="type",
                          values="bc_stock", aggfunc="median").round(3)
    piv.columns = ["exposed" if c == "e" else "inoculated" if c == "i" else c
                   for c in piv.columns]
    print(piv.to_string())

    print()
    print("=" * 78)
    print("3. the most inoculum-like samples in the study")
    print("=" * 78)
    top = key.nsmallest(10, "bc_stock")
    print(top[["sample_name", "lane_num", "type", "absolute_day",
               "bc_stock"]].to_string(index=False,
                                      float_format=lambda v: f"{v:.3f}"))

    print()
    print("=" * 78)
    print("4. for E1 recipients, lane is confounded with sampling day")
    print("=" * 78)
    rec = pd.read_csv("results/recipient_L1_L2.csv")
    print(f"{'recipient':>10} {'t1':>3} {'lane':>7} {'t2':>3} {'lane':>7} "
          f"{'L1':>9} {'L2':>9} {'p_obs':>9}")
    for _, r in rec[rec.experiment == 1].iterrows():
        gp = float(r.gp)
        l1 = key[(key.gp == gp) & (key.day == r.t1_dpi)].lane_num
        l2 = key[(key.gp == gp) & (key.day == r.t2_dpi)].lane_num
        print(f"{int(gp):>10} {int(r.t1_dpi):>3} "
              f"{l1.iloc[0] if len(l1) else '-':>7} {int(r.t2_dpi):>3} "
              f"{l2.iloc[0] if len(l2) else '-':>7} "
              f"{r.L1:>9.1f} {r.L2:>9.1f} {r.p_obs:>9.4f}")
    print()
    print("  Seven of eight have L1 on lane 1 and L2 on lane 2. GP14 is")
    print("  reversed, and GP14 is the animal reported as an expansion outlier.")

    print()
    print("=" * 78)
    print("5. within lane 1, lower viral load goes with greater stock similarity")
    print("=" * 78)
    l1 = key[key.lane_num == "lane1"].copy()
    l1["logt"] = pd.to_numeric(l1.titer, errors="coerce")
    l1 = l1.dropna(subset=["logt"])
    r, p = stats.pearsonr(l1.logt, l1.bc_stock)
    print(f"  corr(log titer, BC to stock) within lane 1: "
          f"r = {r:+.3f}, p = {p:.3f}, n = {len(l1)}")
    print("  consistent with a low-biomass artefact, though GP16-D4 has the")
    print("  lowest titer on the lane and is the least stock-like, so the")
    print("  pattern is not uniform.")
    print()
    print(l1[["sample_name", "type", "absolute_day", "logt", "bc_stock"]]
          .sort_values("bc_stock")
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    Path("results").mkdir(exist_ok=True)
    key.to_csv("results/lane_confound.csv", index=False)
    print("\nwrote results/lane_confound.csv")


if __name__ == "__main__":
    run()
