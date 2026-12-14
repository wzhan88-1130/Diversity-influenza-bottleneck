"""Compare plaque-derived and genome barcode diversity (Section S9).

Call the dominant barcode in each plaque and rarefy the lavage barcode data
to the same sample depth. Compare contraction for animals with plaque data
on both analysis days.
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.holmes_deposit import barcode_analysis_dir

HOLMES = barcode_analysis_dir()

PLAQUE_COUNTS = HOLMES / "plaque_pick_barcode_info" / "all_barcode_count.table.txt"
LAVAGE_COUNTS = HOLMES / "barcode_info" / "all_barcode_count.table.txt"

PURITY_MIN = 0.50   # a plaque is called only if one barcode holds this share
N_RAREFY = 500      # bootstrap draws for the matched-depth genome comparison


def hill1(counts):
    """exp(Shannon) over a vector of abundances."""
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def rarefied_hill1(counts, n_draw, rng, reps=N_RAREFY):
    """
    Mean Hill number when only n_draw individuals are sampled.  Lets a deep
    amplicon sample be compared with a handful of plaques on equal terms.
    """
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    if c.size == 0 or n_draw < 1:
        return np.nan
    p = c / c.sum()
    return float(np.mean([hill1(rng.multinomial(n_draw, p)) for _ in range(reps)]))


def load_plaque_calls():
    """One row per plaque: animal-day, dominant barcode, purity."""
    ct = pd.read_csv(PLAQUE_COUNTS, sep="\t", index_col=0)
    rows = []
    for col in ct.columns:
        m = re.match(r"^(E\d+)_(GP\d+)_D(\d+)_pp(\d+)$", col)
        if m is None:
            continue
        s = ct[col]
        total = float(s.sum())
        if total <= 0:
            continue
        top = s.idxmax()
        rows.append({
            "experiment": int(m.group(1)[1:]),
            "gp": int(m.group(2)[2:]),
            "day": int(m.group(3)),
            "plaque": int(m.group(4)),
            "barcode": top,
            "purity": float(s[top]) / total,
            "reads": int(total),
        })
    return pd.DataFrame(rows)


def load_lavage_counts():
    ct = pd.read_csv(LAVAGE_COUNTS, sep="\t", index_col=0)
    out = {}
    for col in ct.columns:
        m = re.match(r"^(E\d+)[-_](GP\d+)[-_]D(\d+)$", col)
        if m is None:
            continue
        out[(int(m.group(1)[1:]), int(m.group(2)[2:]), int(m.group(3)))] = ct[col].values
    return out


def run():
    rng = np.random.default_rng(29)
    pq = load_plaque_calls()
    lav = load_lavage_counts()

    print("=" * 94)
    print("plaque purity: how cleanly does one barcode dominate each plaque")
    print("=" * 94)
    print(f"  plaques sequenced        {len(pq)}")
    print(f"  median purity            {pq.purity.median():.3f}")
    print(f"  purity >= {PURITY_MIN:.2f}            "
          f"{100 * (pq.purity >= PURITY_MIN).mean():.1f}%")
    print(f"  purity >= 0.90            {100 * (pq.purity >= 0.90).mean():.1f}%")

    pq = pq[pq.purity >= PURITY_MIN].copy()

    # per animal-day
    recs = []
    for (e, gp, day), g in pq.groupby(["experiment", "gp", "day"]):
        n_pl = len(g)
        calls = g.barcode.value_counts().values
        inf_hill = hill1(calls)
        inf_rich = int(len(calls))

        lv = lav.get((e, gp, day))
        gen_hill = hill1(lv) if lv is not None else np.nan
        gen_hill_rar = (rarefied_hill1(lv, n_pl, rng)
                        if lv is not None else np.nan)

        recs.append({
            "exp": e, "gp": gp, "day": day, "n_plaques": n_pl,
            "inf_richness": inf_rich, "inf_hill": inf_hill,
            "gen_hill": gen_hill, "gen_hill_rarefied": gen_hill_rar,
            "ratio_inf_over_gen_rar": inf_hill / gen_hill_rar
            if gen_hill_rar and np.isfinite(gen_hill_rar) else np.nan,
        })

    df = pd.DataFrame(recs).sort_values(["exp", "gp", "day"])
    print()
    print("=" * 94)
    print("infectious vs genome diversity per animal-day")
    print("  inf_hill           = exp(Shannon) over dominant barcodes of the plaques")
    print("  gen_hill           = exp(Shannon) of the lavage amplicon sample (full depth)")
    print("  gen_hill_rarefied  = the same, subsampled to the number of plaques picked")
    print("=" * 94)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "infectious_vs_genome_diversity.csv", index=False)

    # contraction on infectious virus
    print()
    print("=" * 94)
    print("contraction ratio measured on infectious virus")
    print("=" * 94)
    rows = []
    for (e, gp), g in df.groupby(["exp", "gp"]):
        g = g.sort_values("day")
        if len(g) < 2:
            continue
        d1, d2 = g.iloc[0], g.iloc[1]
        if d2.day - d1.day != 1:
            continue
        rows.append({
            "exp": e, "gp": gp, "t1": d1.day, "t2": d2.day,
            "n_pl_t1": d1.n_plaques, "n_pl_t2": d2.n_plaques,
            "inf_L1": d1.inf_hill, "inf_L2": d2.inf_hill,
            "p_obs_infectious": d2.inf_hill / d1.inf_hill,
            "gen_L1_rar": d1.gen_hill_rarefied, "gen_L2_rar": d2.gen_hill_rarefied,
            "p_obs_genome_rar": d2.gen_hill_rarefied / d1.gen_hill_rarefied,
            "gen_L1_full": d1.gen_hill, "gen_L2_full": d2.gen_hill,
            "p_obs_genome_full": d2.gen_hill / d1.gen_hill,
        })
    cd = pd.DataFrame(rows)
    if len(cd):
        print(cd.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        cd.to_csv(out / "infectious_contraction.csv", index=False)
    else:
        print("no animal has plaques on two consecutive days")

    print()
    print(f"wrote {out / 'infectious_vs_genome_diversity.csv'}")


if __name__ == "__main__":
    run()
