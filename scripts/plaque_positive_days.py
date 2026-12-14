"""Repeat contraction estimates using plaque-positive sequencing days (S7.4).

Use the actual elapsed time in the filtering calculation. Report recipients
with fewer than two eligible days separately.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.analysis.recipient_diversity import load_diversity_data
from src.inference.D_estimation import solve_D, growth_only_survival
from src.utils.holmes_deposit import barcode_analysis_dir

C, TL, B = 4.8, 0.25, 10
A = 1.6964
DEPOSIT = barcode_analysis_dir()
DATA = Path("data/pbio.3003352.s007.xlsx")


def classify(p_obs, baseline):
    if p_obs >= 1.0:
        return "no_contraction"
    return "growth_only_sufficient" if p_obs >= baseline else "filter_needed"


def run():
    div = load_diversity_data(DATA)
    div = div[div["type"] == "Exposed"]

    key = pd.read_csv(DEPOSIT / "sample_key.txt", sep="\t")
    key["exp"] = key["experiment"].str.replace("E", "").astype(int)
    positive = set(zip(key.loc[key.plaque == 1, "exp"],
                       key.loc[key.plaque == 1, "unique_animal_num"],
                       key.loc[key.plaque == 1, "absolute_day_num"]))

    published = pd.read_csv("results/recipient_D_hat.csv")[
        ["experiment", "gp", "t1_dpi", "p_obs", "D_Median", "category"]
    ] if "t1_dpi" in pd.read_csv("results/recipient_D_hat.csv").columns else None
    if published is None:
        published = pd.read_csv("results/recipient_L1_L2.csv")[
            ["experiment", "gp", "t1_dpi", "t2_dpi", "p_obs"]
        ].merge(pd.read_csv("results/recipient_D_hat.csv")[
            ["experiment", "gp", "D_Median", "category"]], on=["experiment", "gp"])

    rows, dropped = [], []
    for (exp, gp), grp in div.groupby(["experiment", "gp"]):
        grp = grp.sort_values("day")
        grp = grp[[(exp, gp, int(d)) in positive for d in grp["day"]]]
        if len(grp) < 2:
            dropped.append((exp, gp, len(grp)))
            continue

        d1, d2 = grp.iloc[0], grp.iloc[1]
        L1, L2 = np.exp(d1.shannon_mean), np.exp(d2.shannon_mean)
        dt = float(d2.day - d1.day)
        p_obs = L2 / L1

        baseline = growth_only_survival(dt, A, C, TL, B)
        D_hat, _, _ = solve_D(p_obs=min(p_obs, 5.0), delta_t=dt, A=A, C=C, TL=TL, B=B) \
            if p_obs < 5.0 else (np.nan, True, baseline)

        rows.append({"experiment": exp, "gp": gp, "t1": int(d1.day), "t2": int(d2.day),
                     "delta_t": dt, "L1": L1, "L2": L2, "p_obs": p_obs,
                     "baseline": baseline, "D_hat": D_hat,
                     "category": classify(p_obs, baseline) if p_obs < 5.0
                     else "expansion_outlier"})

    out = pd.DataFrame(rows)
    pub = published.rename(columns={"p_obs": "p_obs_pub", "D_Median": "D_pub",
                                    "category": "category_pub",
                                    "t1_dpi": "t1_pub", "t2_dpi": "t2_pub"})
    cols = [c for c in ["experiment", "gp", "t1_pub", "t2_pub", "p_obs_pub", "D_pub",
                        "category_pub"] if c in pub.columns]
    out = out.merge(pub[cols], on=["experiment", "gp"], how="left")

    pd.set_option("display.width", 260)
    print("Recipients dropped for fewer than two plaque-positive days with diversity data:")
    for exp, gp, n in dropped:
        print(f"  E{exp}-GP{gp:02d}: {n} such day(s)")

    print(f"\n{len(out)} recipients analyzed on plaque-positive days "
          f"(published analysis: {len(pub)})\n")
    print(out.round(4).to_string(index=False))

    changed = out[out["category"] != out["category_pub"]]
    print(f"\nclass changed for {len(changed)} of {len(out)}:")
    print(changed[["experiment", "gp", "p_obs_pub", "category_pub",
                   "p_obs", "category"]].round(4).to_string(index=False))

    fn = out[out["category"] == "filter_needed"]
    print(f"\nfilter needed: {len(fn)} animals "
          f"(" + " ".join(f"GP{g:02d}" for g in fn.gp) + ")")
    print(f"median D-hat: {fn['D_hat'].median():.5f} "
          f"(published {pub['D_pub'][pub.category_pub == 'filter_needed'].median():.5f})")
    print("intervals longer than one day:",
          out.loc[out.delta_t > 1, ["gp", "delta_t"]].to_dict("records"))

    dest = Path("results/plaque_positive_days.csv")
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    run()
