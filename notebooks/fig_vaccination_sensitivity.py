"""
Which life-history parameter should a vaccine target?

Immunity can lower the early growth rate lambda through any of the four rate parameters:

    blocking attachment or entry                  -> A decreases
    inhibited release / killing of producer cells -> B decreases
    neutralizing antibody binding free virions    -> C increases
    restriction delaying progeny release          -> T_L increases

Two panels sharing the horizontal axis (percentage reduction in lambda), so that
mechanisms are compared at MATCHED growth-rate reduction rather than matched parameter
change.

(a) The signed change in each parameter required to achieve that reduction.  Only A, B
    and C appear: R_vir = AB/(A+C) contains no T_L, so no finite eclipse period makes the
    lineage subcritical and a T_L curve would diverge as the reduction approaches 100%.

(b) The resulting ultimate lineage survival 1 - q, for all four.  The T_L curve is exactly
    horizontal, because neither R_vir nor the fixed-point equation
    A q^B - (A+C) q + C = 0 contains T_L: a free virion is removed with probability
    C/(A+C) and otherwise produces B offspring, and the eclipse period fixes only WHEN
    those offspring appear, never HOW MANY.

Each curve inverts the characteristic equation lambda + (A + C) = A B exp(-lambda T_L)
for one parameter with the others held at baseline.  All four inversions are closed form:

    A_req(l)  = (l + C0) / (B0 exp(-l T_L0) - 1)
    B_req(l)  = (l + A0 + C0) exp(l T_L0) / A0
    C_req(l)  = A0 B0 exp(-l T_L0) - l - A0
    T_Lreq(l) = -ln[(l + A0 + C0) / (A0 B0)] / l        (diverges like 1/l as l -> 0)

No title or explanatory note is drawn inside the figure; those belong in the LaTeX caption.

Run from the project root:

    python -m notebooks.fig_vaccination_sensitivity
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "vaccination_sensitivity.png"
CSV_PATH = PROJECT_ROOT / "results" / "vaccination_sensitivity.csv"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Baseline: the median parameter set of Section 2.
A0, C0, B0, TL0 = 1.6964, 4.8, 10.0, 0.25

T_OBS = 2.0      # observation time (days) for G(0,t), matching the analysis window
TL_MAX = 0.50    # upper end of the 5-12 h eclipse range adopted in Section 2.2


def lambda_of(A, C, B, TL):
    if A * B / (A + C) <= 1.0:
        return 0.0
    f = lambda lam: lam + (A + C) - A * B * np.exp(-lam * TL)
    return brentq(f, 0.0, 1e4, xtol=1e-13)


def q_of(A, C, B):
    """Smallest root in [0,1] of A q^B - (A+C) q + C.  Note: NO T_L dependence."""
    if A * B / (A + C) <= 1.0:
        return 1.0
    f = lambda q: A * q ** B - (A + C) * q + C
    return brentq(f, 1e-14, 1.0 - 1e-14, xtol=1e-14)


def G0_of_t(A, C, B, TL, tend, dt=1e-3):
    """G(0,t) by RK4 on the delay equation

        dG/dt = C + A G(t - T_L)^B - (A+C) G(t),  G(0)=0, G(t)=1 for -T_L <= t < 0.

    G(0,t) = Pr[N(t) = 0]: setting x = 0 in E[x^N] keeps only the n = 0 term.
    History before t = 0 is 1; between grid points it is linearly interpolated.
    """
    n = int(round(tend / dt)) + 1
    g = np.zeros(n)
    mu = A + C
    for i in range(n - 1):
        t = i * dt

        def hist(tt, upto=i):
            if tt < 0.0:
                return 1.0
            j = tt / dt
            j0 = int(j)
            if j0 >= upto:
                return g[upto]
            w = j - j0
            return (1.0 - w) * g[j0] + w * g[j0 + 1]

        f = lambda tt, v: C + A * hist(tt - TL) ** B - mu * v
        k1 = f(t, g[i])
        k2 = f(t + dt / 2, g[i] + dt / 2 * k1)
        k3 = f(t + dt / 2, g[i] + dt / 2 * k2)
        k4 = f(t + dt, g[i] + dt * k3)
        g[i + 1] = g[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return g[-1]


def A_required(lam):
    return (lam + C0) / (B0 * np.exp(-lam * TL0) - 1.0)


def B_required(lam):
    return (lam + A0 + C0) * np.exp(lam * TL0) / A0


def C_required(lam):
    return A0 * B0 * np.exp(-lam * TL0) - lam - A0


def TL_required(lam):
    if lam <= 0:
        return np.inf
    return -np.log((lam + A0 + C0) / (A0 * B0)) / lam


def params_for(name, lam):
    """(A, C, B, T_L) achieving growth rate lam through `name`, others at baseline."""
    if name == "A":
        return A_required(lam), C0, B0, TL0
    if name == "B":
        return A0, C0, B_required(lam), TL0
    if name == "C":
        return A0, C_required(lam), B0, TL0
    return A0, C0, B0, TL_required(lam)


BASE = {"A": A0, "B": B0, "C": C0, "T_L": TL0}
IDX = {"A": 0, "C": 1, "B": 2, "T_L": 3}

COL = {"A": "#1f77b4", "B": "#d95f02", "C": "#009E73", "T_L": "#7E57C2"}
STY = {"A": "-", "B": "--", "C": "-.", "T_L": ":"}
NAME = {"A": r"$A$   Infection rate",
        "B": r"$B$   Burst size",
        "C": r"$C$   Clearance rate",
        "T_L": r"$T_L$  Eclipse period"}


def run():
    lam0 = lambda_of(A0, C0, B0, TL0)
    q0 = q_of(A0, C0, B0)
    surv0 = 1.0 - q0
    print(f"baseline: lambda_0 = {lam0:.4f} /day, 1 - q = {surv0:.6f}, "
          f"R_vir = {A0*B0/(A0+C0):.4f}\n")

    print("T_L independence of q (q has no T_L; only lambda moves)")
    for TL in (0.21, 0.25, 0.50, 1.00, 2.00):
        print(f"   T_L={TL:4.2f} d -> lambda={lambda_of(A0, C0, B0, TL):7.4f}   "
              f"1-q={1.0 - q_of(A0, C0, B0):.10f}")
    assert abs(q_of(A0, C0, B0) - q0) < 1e-15

    red = np.linspace(0.0, 1.0, 401)
    lam_t = (1.0 - red) * lam0

    # Panel (a): every curve is Eq. (6) solved for one parameter, including T_L.
    # T_L_required diverges like ln(R_vir)/lambda as lambda -> 0, so its curve leaves
    # the axis; that divergence is the point, and the axis is clipped to show it.
    par = {n: np.array([params_for(n, l)[IDX[n]] for l in lam_t])
           for n in ("A", "B", "C", "T_L")}
    pct = {n: 100.0 * (par[n] / BASE[n] - 1.0) for n in par}          # signed % change

    # Panel (b): the finite-time quantity 1 - G(0,2) that the rest of the paper uses,
    # from the delay equation rather than the fixed point.  Along A, B and C it tracks
    # 1 - q to within 0.02, and it does NOT fall to zero at a 100% reduction: at
    # R_vir = 1 ultimate extinction is certain but has not happened by two days.
    red_b = np.linspace(0.0, 1.0, 61)          # coarser: each point is a DDE solve
    lam_b = (1.0 - red_b) * lam0
    survG = {n: np.array([1.0 - G0_of_t(*params_for(n, l), T_OBS) for l in lam_b])
             for n in ("A", "B", "C")}

    # The T_L curve is drawn only over the eclipse range Section 2.2 supports,
    # 5-12 h.  Beyond about 0.6 d, 1 - G(0,2) develops a sawtooth as the number of
    # completed bursts floor(t/T_L) steps down, which is an artefact of extrapolating
    # T_L rather than a property of the model at plausible parameters.
    TL_grid = np.linspace(TL0, TL_MAX, 25)
    red_TL = np.array([1.0 - lambda_of(A0, C0, B0, tl) / lam0 for tl in TL_grid])
    survG_TL = np.array([1.0 - G0_of_t(A0, C0, B0, tl, T_OBS) for tl in TL_grid])

    # 1 - q is still computed, to report how close the two are.
    surv = {n: np.array([1.0 - q_of(*params_for(n, l)[:3]) for l in lam_b])
            for n in ("A", "B", "C")}
    surv["T_L"] = np.full_like(red_b, surv0)   # exact: q does not depend on T_L
    gap = max(abs(survG[n] - surv[n]).max() for n in ("A", "B", "C"))
    print(f"\nmax |[1-G(0,2)] - [1-q]| over the A, B and C paths: {gap:.4f}")

    def q_eq14(lam):
        """(1-q^B)/(1-q) = (lam + B C e^{-lam T_L})/(lam + C): the A-path closed form."""
        tgt = (lam + B0 * C0 * np.exp(-lam * TL0)) / (lam + C0)
        if tgt >= B0:
            return 1.0
        return brentq(lambda q: (1.0 - q ** B0) / (1.0 - q) - tgt,
                      1e-14, 1.0 - 1e-14, xtol=1e-14)

    err14 = max(abs(surv["A"][i] - (1.0 - q_eq14(lam_b[i]))) for i in range(0, len(red_b), 5))
    print(f"Eq.(14) reproduces Eq.(7) on the A path to {err14:.1e}")
    assert err14 < 1e-12

    print("\nparameter change required (%), and 1 - G(0,2) [1 - q in brackets]")
    print(f"{'red %':>6} | {'dA%':>7} {'dB%':>7} {'dC%':>7} | "
          f"{'A':>16} {'B':>16} {'C':>16}")
    for r in (0, 25, 50, 75, 100):
        i = int(np.argmin(np.abs(100 * red_b - r)))
        j = int(np.argmin(np.abs(100 * red - r)))
        cells = " ".join(f"{survG[n][i]:7.4f} [{surv[n][i]:.4f}]" for n in ("A", "B", "C"))
        print(f"{100*red_b[i]:6.0f} | {pct['A'][j]:7.1f} {pct['B'][j]:7.1f} "
              f"{pct['C'][j]:7.1f} | {cells}")
    print(f"\nT_L path over the supported {TL0*24:.0f}-{TL_MAX*24:.0f} h range: "
          f"reduction 0-{100*red_TL[-1]:.1f}%, "
          f"1-G(0,2) {survG_TL[0]:.4f} -> {survG_TL[-1]:.4f}")

    out = pd.DataFrame({"lambda_reduction_pct": 100 * red, "lambda_target": lam_t})
    for n in ("A", "B", "C", "T_L"):
        out[f"{n}_value"] = par[n]
        out[f"{n}_change_pct"] = pct[n]
    out_b = pd.DataFrame({"lambda_reduction_pct": 100 * red_b})
    for n in ("A", "B", "C"):
        out_b[f"{n}_surv_G02"] = survG[n]
        out_b[f"{n}_surv_1mq"] = surv[n]
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CSV_PATH, index=False)
    out_b.to_csv(str(CSV_PATH).replace(".csv", "_survival.csv"), index=False)

    # plot: no title or notes inside the figure
    x = 100 * red
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))

    for n in ("A", "B", "C", "T_L"):
        ax1.plot(x, pct[n], STY[n], color=COL[n], linewidth=2.6, label=NAME[n])
    ax1.axhline(0, color="0.6", linewidth=0.9)
    ax1.set_ylabel("Parameter change from baseline (%)", fontsize=16)
    ax1.set_ylim(-85, 270)
    # T_L leaves the panel near a 64% reduction; say so rather than letting the
    # clipped curve read as a plotting fault.
    xo = float(np.interp(268.0, pct["T_L"], x))
    ax1.annotate(r"$T_L \to \infty$", xy=(xo, 268), xytext=(-6, -30),
                 textcoords="offset points", fontsize=13, color=COL["T_L"],
                 ha="right")
    # upper left is the only region clear of all four curves in this panel
    ax1.legend(fontsize=12, loc="upper left", frameon=False)

    ax2.plot(100 * red_TL, survG_TL, STY["T_L"], color=COL["T_L"], linewidth=2.6,
             label=NAME["T_L"])
    ax2.plot(100 * red_TL[-1], survG_TL[-1], "o", color=COL["T_L"], markersize=6,
             markeredgecolor="k", markeredgewidth=0.5, zorder=5)
    ax2.annotate(r"$T_L = 12$ h", xy=(100 * red_TL[-1], survG_TL[-1]),
                 xytext=(4, -14), textcoords="offset points", fontsize=12,
                 color=COL["T_L"])
    for n in ("B", "A", "C"):
        ax2.plot(100 * red_b, survG[n], STY[n], color=COL[n], linewidth=2.6,
                 label=NAME[n])
    # The manuscript's own phrasing: G counts free virions, so this is not "survival".
    ax2.set_ylabel("Represented in the free-virion\n" r"pool at $t = 2$ d", fontsize=16)
    ax2.set_ylim(0, 1.10 * surv0)
    # lower left is clear of all four curves in this panel
    ax2.legend(fontsize=13, loc="lower left", frameon=False)

    for ax in (ax1, ax2):
        ax.set_xlabel(r"Reduction in growth rate $\lambda$ (%)", fontsize=17)
        ax.set_xlim(0, 100)
        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"\nwrote {OUTPUT_PATH}")
    print(f"wrote {CSV_PATH}")


if __name__ == "__main__":
    run()
