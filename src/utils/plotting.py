import matplotlib.pyplot as plt
import numpy as np


def plot_lambda_vs_A(params, lambda_data=None):
    """
    Plot analytic mapping A(lambda) with asymptote at lambda_crit.

    Parameters
    ----------
    params : dict
        Must contain B, C, T_L.
    lambda_data : array-like, optional
        Per-animal lambda values to overlay as data points.
    """

    B = params["B"]
    C = params["C"]
    T_L = params["T_L"]

    lam_crit = np.log(B) / T_L

    fig, ax = plt.subplots()

    # Curve up to just below the asymptote
    lam = np.linspace(0.01, lam_crit - 0.15, 600)
    A = (lam + C) / (B * np.exp(-lam * T_L) - 1)

    ax.plot(lam, A, linewidth=2)

    # Vertical asymptote at lambda_crit
    ax.axvline(lam_crit, color="grey", linestyle="--", linewidth=1)
    ax.text(lam_crit - 0.15, 27, r"$\lambda_{\mathrm{crit}}$",
            fontsize=16, color="grey", ha="right", va="top")

    # Overlay per-animal data points if provided
    if lambda_data is not None:
        lam_pts = np.asarray(lambda_data, dtype=float)
        A_pts = (lam_pts + C) / (B * np.exp(-lam_pts * T_L) - 1)
        ax.scatter(lam_pts, A_pts, color="C1", zorder=5, s=35,
                   edgecolors="k", linewidths=0.5,
                   label="per-animal estimates")
        ax.legend(fontsize=14, loc="upper left")

    ax.set_xlabel(r"$\lambda$ (day$^{-1}$)", fontsize=18)
    ax.set_ylabel(r"$A$ (day$^{-1}$)", fontsize=18)

    ax.tick_params(axis='both', labelsize=18)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 30)
    ax.set_xlim(0, lam_crit + 0.3)

    fig.tight_layout()

    return fig
