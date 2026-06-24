import matplotlib.pyplot as plt
import numpy as np



# Plot λ Distribution Histogram
def plot_lambda_histogram(lambda_df):

    fig, ax = plt.subplots()

    ax.hist(lambda_df["lambda"], bins=20)
    ax.set_xlabel("λ (per day)", fontsize=18)
    ax.set_ylabel("Frequency", fontsize=18)
    ax.set_title("Distribution of Early Growth Rates (λ)", fontsize=18)
    # plt.show()
    ax.tick_params(axis='both', labelsize=18)

    fig.tight_layout()
    return fig



def plot_A_distribution(A_df, params=None):
    """
    Plot histogram of inferred A values.
    Returns matplotlib Figure object.
    """

    fig, ax = plt.subplots()

    ax.hist(A_df["A"], bins=20)

    ax.set_xlabel("A (infection rate per day)", fontsize=18)
    ax.set_ylabel("Frequency", fontsize=18)
    ax.tick_params(axis='both', labelsize=18)

    ax.set_title("Distribution of inferred A", fontsize=18)

    return fig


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

def plot_extinction_quantiles(t, p_q1, p_med, p_q3, params):
    """
    Plot growth-only extinction curves for λ quantiles.
    
    Parameters
    ----------
    t : array
        Time grid.
    p_q1, p_med, p_q3 : array
        Extinction probabilities for Q1, median, Q3 λ.
    params : dict
        Dictionary containing B, C, T_L.
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """

    fig, ax = plt.subplots()

    ax.plot(t, p_q1, label=r"$Q_1(\lambda)$")
    ax.plot(t, p_med, label=r"$\mathrm{Median}(\lambda)$")
    ax.plot(t, p_q3, label=r"$Q_3(\lambda)$")

    ax.set_xlabel("Time (days)", fontsize=16)
    ax.set_ylabel("Growth-only extinction probability", fontsize=18)

    ax.tick_params(axis='both', labelsize=18)

    ax.legend(fontsize=18)

    fig.tight_layout()

    return fig

def plot_extinction_A_quantiles(t, p1, p2, p3, params):
    """
    Plot extinction curves corresponding to Q1/median/Q3 A values.
    """

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(t, p1, label=r"$Q_1(A)$", linewidth=2)
    ax.plot(t, p2, label=r"$\mathrm{Median}(A)$", linewidth=2)
    ax.plot(t, p3, label=r"$Q_3(A)$", linewidth=2)

    ax.set_xlabel("Time (days)", fontsize=16)
    ax.set_ylabel("Growth-only extinction probability", fontsize=16)

    ax.legend(fontsize=16)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.3)

    return fig