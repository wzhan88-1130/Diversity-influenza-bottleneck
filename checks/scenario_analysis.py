"""Independent implementation of the scenario analysis in Supplementary
Section S11.4.

The table and the three figures of Section S11.4 were produced by separate
code that is not part of this archive. This script was written afterwards to
check that analysis from its description in the supplement. It follows the
same design but draws its own random settings, so its numbers agree with the
published ones closely and not digit for digit. The comparison with the
published table is printed at the end of the first part.

Part 1, scenario analysis. For each of the 23 donor growth rates, 1,024
Latin hypercube settings of B (integers 5 to 20), C (2.4 to 7.2 per day) and
T_L (5 to 12 hours) are drawn. Settings with B exp(-lambda T_L) > 1 are kept
and A is recalculated from the growth rate at each of them. The growth-only
representation probability 1 - G(0, 1) is compared with the observed ratio of
each of the 23 recipients, and D is fitted where the ratio is below it. Two
designs are run and averaged with equal weight for each donor.

Part 2, Shapley effects. For each donor the variance of 1 - G(0, 1) over the
admissible settings is divided among B, C and T_L. The conditional variances
use 600 outer settings and 16 inner draws from the conditional distribution
of the inputs that vary, which keeps the dependence between B and T_L that
the admissibility condition creates. Two independent runs are reported.

The generating function is solved with the scheme of
checks/global_sensitivity_fine_grid.py, which treats all settings at once.

Run from the archive root with

    python checks/scenario_analysis.py

It takes about six minutes.

Reads   results/donor_estimates_by_animal.csv and results/recipient_D_hat.csv
Writes  results/scenario_recipient_table.csv
        results/scenario_growth_by_donor.csv
        results/scenario_shapley_by_donor.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TMIN, TMAX = 5 / 24, 0.5
CMIN, CMAX = 2.4, 7.2
BMIN, BMAX = 5, 20
DESIGN_SEEDS = (11, 12)
SHAPLEY_SEEDS = (2026, 2027)
N_OUTER, N_INNER = 600, 16

# Table S20 of the supplement as published: share below the baseline in
# percent, median and quartiles of fitted D, and number of scenarios.
PUBLISHED = {
    "GP12": (99.2, 0.00074, 0.00030, 0.00139, 45491),
    "GP02": (99.1, 0.00136, 0.00055, 0.00258, 45474),
    "GP04": (99.1, 0.00254, 0.00102, 0.00484, 45448),
    "GP08": (99.1, 0.00302, 0.00121, 0.00574, 45444),
    "GP06": (99.0, 0.00671, 0.00266, 0.01300, 45403),
    "GP26": (98.9, 0.01072, 0.00420, 0.02117, 45375),
    "GP42": (98.2, 0.02191, 0.00836, 0.04618, 45064),
    "GP10": (98.2, 0.02202, 0.00840, 0.04644, 45055),
    "GP34": (93.1, 0.04383, 0.01654, 0.10744, 42674),
    "GP38": (85.6, 0.05973, 0.02323, 0.16128, 39150),
    "GP36": (78.1, 0.07061, 0.02862, 0.19821, 35614),
    "GP46": (61.4, 0.09314, 0.03920, 0.26144, 27772),
    "GP48": (44.3, 0.11700, 0.04629, 0.30942, 19729),
    "GP25": (22.3, 0.13331, 0.04089, 0.32289, 9477),
    "GP28": (19.8, 0.13776, 0.04049, 0.32278, 8330),
    "GP27": (4.3, 0.16995, 0.06878, 0.42743, 1597),
    "GP16": (1.6, 0.20426, 0.08448, 0.42799, 578),
}


def G_vec(x, A, C, TL, B, t_end=1.0, n=300):
    """G(x, t_end) for arrays of settings. Method of steps, exact integrating
    factor, forcing taken linear in time on each step of length TL / n."""
    A = np.asarray(A, float); C = np.asarray(C, float)
    TL = np.asarray(TL, float); B = np.asarray(B, float)
    S = A.size
    x = np.broadcast_to(np.asarray(x, float), (S,)).copy()
    mu = A + C
    h = TL / n
    e = np.exp(-mu * h)
    z = mu * h
    wb = (z - 1.0 + e) / (mu * z)
    wa = (1.0 - e) / mu - wb
    r = t_end / h
    j = np.floor(r).astype(int)
    frac = r - j
    K = int(j.max()) + 1
    hist = np.empty((n + 1, S))
    hist[0] = x
    G = x.copy()
    out = np.full(S, np.nan)
    F_one = C + A
    F_l = F_one.copy()
    for k in range(K):
        if k + 1 <= n:
            F_r = F_one
            if k == 0:
                F_l = F_one
        else:
            F_r = C + A * np.power(hist[(k + 1 - n) % (n + 1)], B)
        if k == n:
            F_l = C + A * np.power(hist[0], B)
        Gn = e * G + wa * F_l + wb * F_r
        hit = j == k
        if hit.any():
            out[hit] = G[hit] + frac[hit] * (Gn[hit] - G[hit])
        G = Gn
        hist[(k + 1) % (n + 1)] = G
        F_l = F_r
    return out


def A_of(lam, B, C, T):
    """Infection rate implied by a growth rate at the given B, C and T_L."""
    return (lam + C) / (B * np.exp(-lam * T) - 1.0)


def wquant(v, w, qs):
    """Weighted quantiles of v."""
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q), v.size - 1)]) for q in qs]


def lhs(seed, m=1024):
    """One Latin hypercube design of B, C and T_L."""
    u = qmc.LatinHypercube(d=3, seed=seed).random(m)
    Bv = np.minimum(BMIN + np.floor(u[:, 0] * (BMAX - BMIN + 1)), BMAX)
    Cv = CMIN + u[:, 1] * (CMAX - CMIN)
    Tv = TMIN + u[:, 2] * (TMAX - TMIN)
    return Bv, Cv, Tv


def scenario_part(lams, lam24, pobs, names):
    start = time.time()
    below = {s: {} for s in DESIGN_SEEDS}      # design -> donor -> recipient -> share
    Dvals = {g: [] for g in names}
    Dwts = {g: [] for g in names}
    counts = {g: 0 for g in names}
    base_by_donor = {}
    admissible_by_donor = {}
    n_adm_total = 0
    for seed in DESIGN_SEEDS:
        Bv, Cv, Tv = lhs(seed)
        for d, lam in lams.items():
            ok = Bv * np.exp(-lam * Tv) > 1.0
            Bq, Cq, Tq = Bv[ok], Cv[ok], Tv[ok]
            Aq = A_of(lam, Bq, Cq, Tq)
            base = 1.0 - G_vec(0.0, Aq, Cq, Tq, Bq, n=300)
            assert np.isfinite(base).all()
            n_adm_total += ok.sum()
            base_by_donor.setdefault(d, []).append(base)
            admissible_by_donor.setdefault(d, []).append(float(ok.mean()))
            below[seed][d] = {g: float((pobs[g] < base).mean()) if pobs[g] < 1 else 0.0
                              for g in names}
            # fitted D for every recipient below the baseline, all at once
            which, where = [], []
            for g in names:
                if pobs[g] >= 1:
                    continue
                f = np.where(pobs[g] < base)[0]
                if f.size:
                    which.append(np.full(f.size, names.index(g)))
                    where.append(f)
            if not where:
                continue
            gi = np.concatenate(which)
            ii = np.concatenate(where)
            p = np.array([pobs[names[k]] for k in gi])
            lo = np.full(ii.size, np.log(1e-9))
            hi = np.zeros(ii.size)
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                surv = 1.0 - G_vec(1.0 - np.exp(mid), Aq[ii], Cq[ii], Tq[ii], Bq[ii], n=200)
                up = surv > p
                hi = np.where(up, mid, hi)
                lo = np.where(up, lo, mid)
            Dq = np.exp(0.5 * (lo + hi))
            for k in np.unique(gi):
                sel = gi == k
                g = names[k]
                Dvals[g].append(Dq[sel])
                Dwts[g].append(np.full(sel.sum(), 1.0 / ok.sum()))
                counts[g] += int(sel.sum())
        print(f"  design with seed {seed} done ({time.time() - start:.0f} s)", flush=True)

    print(f"\nadmissible settings over both designs and all donors: {n_adm_total}")
    share = {s: pd.DataFrame(below[s]).mean(axis=1) * 100 for s in DESIGN_SEEDS}
    tab = pd.DataFrame({"p_obs": pd.Series(pobs),
                        "below_design_1": share[DESIGN_SEEDS[0]],
                        "below_design_2": share[DESIGN_SEEDS[1]]})
    tab["below_pct"] = tab[["below_design_1", "below_design_2"]].mean(axis=1)
    contraction = tab["p_obs"] < 1
    tab["above_pct"] = np.where(contraction, 100.0 - tab["below_pct"], 0.0)
    tab["none_pct"] = np.where(contraction, 0.0, 100.0)
    rows = []
    for g in names:
        if counts[g]:
            v = np.concatenate(Dvals[g])
            w = np.concatenate(Dwts[g])
            q = wquant(v, w, (0.25, 0.5, 0.75))
            rows.append((g, q[1], q[0], q[2], counts[g]))
        else:
            rows.append((g, np.nan, np.nan, np.nan, 0))
    fitted = pd.DataFrame(rows, columns=["recipient", "D_median", "D_q25", "D_q75",
                                         "scenarios"]).set_index("recipient")
    tab = tab.join(fitted).loc[names]
    tab.index.name = "recipient"
    pd.set_option("display.width", 220)
    print("\n=== recipient table ===")
    print(tab.to_string(float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.1f}"))
    print("largest difference between the two designs, percentage points:",
          round(float((tab.below_design_1 - tab.below_design_2).abs().max()), 2))
    single = int(((tab.below_pct >= 98) | (tab.below_pct <= 2)).sum())
    print("recipients with one category in at least 98% of scenarios:", single,
          f"(below in at least 98%: {int((tab.below_pct >= 98).sum())},",
          f"below in at most 2%: {int((tab.below_pct <= 2).sum())})")

    growth = []
    for d, lam in lams.items():
        v = np.concatenate(base_by_donor[d])
        q = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
        growth.append((int(d), lam, 100 * np.mean(admissible_by_donor[d]), *q))
    growth = pd.DataFrame(growth, columns=["donor", "lambda_per_day", "admissible_pct",
                                           "min", "q25", "median", "q75", "max"])
    print(f"scenario median of the growth-only representation probability: "
          f"{growth['median'].iloc[0]:.3f} for the donor with the lowest growth rate, "
          f"{growth['median'].iloc[-1]:.3f} for the highest")

    Bv, Cv, Tv = lhs(DESIGN_SEEDS[0])
    ok24 = Bv * np.exp(-lam24 * Tv) > 1.0
    print(f"donor 24, growth rate {lam24:.2f} per day, left out: admissible in "
          f"{100 * ok24.mean():.1f}% of settings, smallest admissible B = {int(Bv[ok24].min())}, "
          f"largest admissible T_L = {24 * Tv[ok24].max():.1f} h")

    pub = pd.DataFrame.from_dict(PUBLISHED, orient="index",
                                 columns=["below_pct", "D_median", "D_q25", "D_q75", "scenarios"])
    mine = tab.loc[pub.index]
    print("\n=== comparison with the published Table S20 ===")
    print("largest difference in the share below the baseline, percentage points:",
          round(float((mine.below_pct - pub.below_pct).abs().max()), 2))
    rel = (mine.D_median / pub.D_median - 1).abs() * 100
    many = pub.scenarios >= 5000
    print(f"relative difference in median fitted D: at most {rel[many].max():.1f}% for the "
          f"{int(many.sum())} recipients with at least 5,000 scenarios below the baseline, "
          f"at most {rel[~many].max():.1f}% for the other {int((~many).sum())}")
    print("recipients with no scenario below the baseline in both:",
          sorted(set(names) - set(pub.index)) == sorted(tab.index[tab.scenarios == 0]))

    tab.to_csv(RESULTS / "scenario_recipient_table.csv", float_format="%.6g")
    growth.to_csv(RESULTS / "scenario_growth_by_donor.csv", index=False, float_format="%.6g")
    return tab


def shapley_run(seed, lams):
    rng = np.random.default_rng(seed)

    def draw_joint(lam, m):
        out, need = [], m
        while need > 0:
            Bq = rng.integers(BMIN, BMAX + 1, size=2 * need + 64).astype(float)
            Tq = rng.uniform(TMIN, TMAX, size=Bq.size)
            ok = Bq * np.exp(-lam * Tq) > 1.0
            out.append(np.column_stack([Bq[ok], Tq[ok]]))
            need -= ok.sum()
        bt = np.concatenate(out)[:m]
        return bt[:, 0], rng.uniform(CMIN, CMAX, size=m), bt[:, 1]

    def draw_B_given_T(lam, T):
        lo = np.maximum(BMIN, np.floor(np.exp(lam * T)) + 1)
        return np.floor(lo + rng.random(T.size) * (BMAX - lo + 1))

    def draw_T_given_B(lam, Bq):
        hi = np.minimum(TMAX, np.log(Bq) / lam) if lam > 0 else np.full(Bq.size, TMAX)
        return TMIN + rng.random(Bq.size) * (hi - TMIN)

    def Y(lam, Bq, Cq, Tq):
        return 1.0 - G_vec(0.0, A_of(lam, Bq, Cq, Tq), Cq, Tq, Bq, n=300)

    res = []
    for d, lam in lams.items():
        Bj, Cj, Tj = draw_joint(lam, 6000)
        V = Y(lam, Bj, Cj, Tj).var()
        c = {}
        for U in ("B", "C", "T", "BC", "BT", "CT"):
            Bo, Co, To = draw_joint(lam, N_OUTER)
            Bq = np.repeat(Bo, N_INNER)
            Cq = np.repeat(Co, N_INNER)
            Tq = np.repeat(To, N_INNER)
            if U == "B":
                Bq = draw_B_given_T(lam, Tq)
            elif U == "C":
                Cq = rng.uniform(CMIN, CMAX, size=Cq.size)
            elif U == "T":
                Tq = draw_T_given_B(lam, Bq)
            elif U == "BC":
                Bq = draw_B_given_T(lam, Tq)
                Cq = rng.uniform(CMIN, CMAX, size=Cq.size)
            elif U == "CT":
                Tq = draw_T_given_B(lam, Bq)
                Cq = rng.uniform(CMIN, CMAX, size=Cq.size)
            elif U == "BT":
                Bq, _, Tq = draw_joint(lam, Bq.size)
            y = Y(lam, Bq, Cq, Tq).reshape(N_OUTER, N_INNER)
            c[U] = y.var(axis=1, ddof=1).mean() / V
        pB = c["B"] / 3 + (c["BC"] - c["C"]) / 6 + (c["BT"] - c["T"]) / 6 + (1 - c["CT"]) / 3
        pC = c["C"] / 3 + (c["BC"] - c["B"]) / 6 + (c["CT"] - c["T"]) / 6 + (1 - c["BT"]) / 3
        pT = c["T"] / 3 + (c["BT"] - c["B"]) / 6 + (c["CT"] - c["C"]) / 6 + (1 - c["BC"]) / 3
        res.append((int(d), lam, pB, pC, pT))
    return pd.DataFrame(res, columns=["donor", "lambda_per_day", "B", "C", "T_L"]).set_index("donor")


def shapley_part(lams):
    print("\n=== Shapley effects within donor, two independent runs, in percent ===")
    runs = [shapley_run(seed, lams) for seed in SHAPLEY_SEEDS]
    both = runs[0].join(runs[1][["B", "C", "T_L"]], rsuffix="_run_2")
    both = both.rename(columns={"B": "B_run_1", "C": "C_run_1", "T_L": "T_L_run_1"})
    shares = [c for c in both.columns if c != "lambda_per_day"]
    both[shares] = 100 * both[shares]
    print(both.to_string(float_format=lambda v: f"{v:.1f}" if v > 10 or v < 0 else f"{v:.3f}"))
    for k, r in enumerate(runs, 1):
        arr = r[["B", "C", "T_L"]].to_numpy()
        first = arr.argmax(axis=1)
        print(f"run {k}: mean shares of B, C, T_L = {np.round(100 * arr.mean(axis=0), 1)}, "
              f"B first for {int((first == 0).sum())} donors, "
              f"C first for donors {list(r.index[first == 1])}, "
              f"T_L first for donors {list(r.index[first == 2])}")
    both.to_csv(RESULTS / "scenario_shapley_by_donor.csv", float_format="%.6g")


def main():
    start = time.time()
    donors = pd.read_csv(RESULTS / "donor_estimates_by_animal.csv")
    lam_all = donors.set_index("animal")["lambda_per_day"]
    lam24 = float(lam_all.loc[24])
    lams = lam_all.drop(24).sort_values()
    rec = pd.read_csv(RESULTS / "recipient_D_hat.csv")
    rec = rec[rec["category"] != "expansion_outlier"]
    pobs = {f"GP{int(g):02d}": float(p) for g, p in zip(rec.gp, rec.p_obs)}
    names = sorted(pobs, key=pobs.get)
    print(f"donors {len(lams)}, recipients {len(pobs)}, growth rates "
          f"{lams.min():.3f} to {lams.max():.3f} per day")

    scenario_part(lams, lam24, pobs, names)
    shapley_part(lams)
    print(f"\nwrote results/scenario_recipient_table.csv, results/scenario_growth_by_donor.csv, "
          f"results/scenario_shapley_by_donor.csv ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
