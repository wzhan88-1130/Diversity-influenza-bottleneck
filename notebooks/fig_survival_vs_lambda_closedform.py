"""
Composite map from early exponential growth rate (lambda) to lineage
survival probability (1 - q), computed from the closed-form relation.

Closed-form relation
--------------------
The ultimate extinction probability q of a lineage founded by a single
free virion is the root in (0, 1) of

        1 + q + q^2 + ... + q^(B-1)  =  (1 - q^B) / (1 - q)
                                     =  (lambda + B*C*exp(-lambda*T_L)) / (lambda + C)

obtained by composing the stability-constrained inversion lambda -> A
with the branching-process fixed-point equation for q, and factoring out
the trivial root q = 1. The lineage survival probability is 1 - q.

Output: results/figures/survival_vs_lambda.png
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# Output path: anchored to the project root (parent of this script's folder),
# so the script works regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "survival_vs_lambda.png"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# -- Parameters --------------------------------------------------
B = 10.0       # burst size (PFU per cell)
C = 4.8        # clearance rate (day^-1)
T_L = 0.25     # eclipse (latent) period (days)

lam_crit = np.log(B) / T_L   # upper feasibility limit, ~ 9.21 day^-1

# -- Per-animal lambda estimates (stability-filtered, n = 23) ----
lambda_data = np.array([
    2.0437, 2.5257, 3.3242, 3.2879, 1.8971, 1.4827, 2.9223, 1.7207,
    1.6094, 4.3820, 3.4657, 6.2791, 3.8250, 5.2495, 1.4318, 0.3604,
    0.0741, 3.1676, 2.5802, 2.8239, 1.6503, 2.3026, 1.4214,
])


# -- Closed-form survival map ------------------------------------
def survival_prob(lam):
    """Lineage survival probability 1 - q from the closed-form relation.

    Solves  1 + q + ... + q^(B-1) = (lambda + B*C*exp(-lambda*T_L))/(lambda + C)
    for the unique q in (0, 1).
    """
    target = (lam + B * C * np.exp(-lam * T_L)) / (lam + C)

    # The geometric sum S(q) = (1 - q^B)/(1 - q) increases from 1 (q -> 0)
    # to B (q -> 1). A survival root in (0, 1) exists only for 1 < target < B;
    # target = B at lambda = 0 (critical), giving q = 1 and survival 0.
    if target >= B:
        return 0.0

    geom_sum = lambda q: (1.0 - q ** B) / (1.0 - q)
    q = brentq(lambda q: geom_sum(q) - target, 1e-12, 1.0 - 1e-12)
    return 1.0 - q


# -- Evaluate ----------------------------------------------------
lam_curve = np.linspace(0.01, lam_crit - 0.3, 500)
surv_curve = np.array([survival_prob(l) for l in lam_curve])

surv_data = np.array([survival_prob(l) for l in lambda_data])

print(f"lambda_crit    = {lam_crit:.4f} day^-1")
print(f"lambda range   = {lambda_data.min():.4f} to {lambda_data.max():.4f} day^-1")
print(f"survival range = {surv_data.min():.6f} to {surv_data.max():.6f}")
print(f"survival ratio = {surv_data.max() / surv_data.min():.1f}x")


# -- Plot --------------------------------------------------------
fig, ax = plt.subplots()

ax.plot(lam_curve, surv_curve, linewidth=2)
ax.scatter(lambda_data, surv_data, color="C1", zorder=5, s=35,
           edgecolors="k", linewidths=0.5, label="per-animal estimates")

ax.axvline(lam_crit, color="grey", linestyle="--", linewidth=1)
ax.text(lam_crit - 0.15, 0.05, r"$\lambda_{\mathrm{crit}}$",
        fontsize=16, color="grey", ha="right", va="bottom")

ax.set_xlabel(r"$\lambda$ (day$^{-1}$)", fontsize=18)
ax.set_ylabel(r"Lineage survival probability $1-q$", fontsize=16)
ax.tick_params(axis="both", labelsize=18)
ax.legend(fontsize=14, loc="upper left")
ax.set_xlim(0, lam_crit + 0.3)
ax.set_ylim(0, 1.0)
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
print(f"\nSaved to {OUTPUT_PATH}")
