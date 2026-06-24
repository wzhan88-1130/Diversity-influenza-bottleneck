from pathlib import Path
from src.utils.data_processing import load_s2_data, filter_early_phase
from src.inference.lambda_estimation import estimate_lambda_dpi12, summarize_lambda
from src.utils.plotting import (
    plot_lambda_histogram,
    plot_A_distribution,
    plot_lambda_vs_A,
    plot_extinction_quantiles,
    plot_extinction_A_quantiles
)

import numpy as np
import matplotlib.pyplot as plt
import src.utils.plotting as plotting
print("Plotting module path:", plotting.__file__)
print(dir(plotting))

from src.models.viral_growth import G_eq_all_steps, p_ext_growth_exact, p_ext_growth_numeric  # :contentReference[oaicite:2]{index=2}
from src.inference.A_estimation import (
    add_A_column,
    summarize_A,
    lambda_quantiles,
    compute_A_from_lambda
)
from src.inference.clearance_estimation import (
    estimate_clearance_half_life,
    summarize_half_life
)



def main():

    # Project root directory
    BASE_DIR = Path(__file__).resolve().parents[1]

    # Create results/figures directory
    results_dir = BASE_DIR / "results"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Path to data file
    DATA_PATH = BASE_DIR / "data" / "pbio.3003352.s007.xlsx"

    df = load_s2_data(DATA_PATH)
    df_early = filter_early_phase(df)

    lambda_df = estimate_lambda_dpi12(df)
    summary = summarize_lambda(lambda_df)

    print("Lambda Summary")
    print(summary)

    # Save the lambda histogram figure
    fig1 = plot_lambda_histogram(lambda_df)
    print("fig1 is:", fig1)
    print("type:", type(fig1))
    fig1.savefig(
         fig_dir / "lambda_histogram.png",
         dpi=300,
         bbox_inches="tight"
    )
    plt.close(fig1)

    # Approach 6: propagate full λ distribution → A distribution
    #  ---- choose biological parameters (you set these) ----
    # B = 10.0     # example only
    # C = 4.8      # per day (example only)
    # T_L = 0.25   # days (example only) ~ 7.2 hours
    params = {
    "B": 10.0,
    "C": 4.8,
    "T_L": 0.25}
    print("\nChosen biological parameters:")
    for k, v in params.items():
        print(f"{k} = {v}")
    
    # ---- stability filter BEFORE computing A ----
    threshold = 1.05

    lambda_df["stability"] = (
    params["B"] * np.exp(-lambda_df["lambda"] * params["T_L"])
    )

    lambda_df_stable = lambda_df[
    lambda_df["stability"] > threshold
    ].copy()

    print(f"\nRemoved {len(lambda_df) - len(lambda_df_stable)} unstable λ values.")
    print("Original max λ:", lambda_df["lambda"].max())
    print("Stable max λ:", lambda_df_stable["lambda"].max())
    # ---- now compute A only from stable λ ----
    A_df = add_A_column(lambda_df_stable, **params, drop_invalid=True)
    A_summary = summarize_A(A_df)

    print("\nApproach 6: A distribution summary (from all λ_i)")
    print(A_summary)

    

    figA = plot_A_distribution(A_df, params=params)
    figA.savefig(fig_dir / "A_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(figA)

    fig_conti = plot_lambda_vs_A(params)
    fig_conti.savefig(fig_dir / "lambda_vs_A.png", dpi=300, bbox_inches="tight")  
    plt.close(fig_conti)

    # Approach 7: Q1/median/Q3 λ sensitivity band → extinction curves
    q = lambda_quantiles(lambda_df_stable)
    A_q1 = compute_A_from_lambda(q["q1"], **params)
    A_med = compute_A_from_lambda(q["median"], **params)
    A_q3 = compute_A_from_lambda(q["q3"], **params)
    
    t = np.linspace(0, 2.01, 300)

    
    # extinction curves
    # p_ext_growth_exact      → analytic (t < 2TL)
    # p_ext_growth_numeric    → JiTCDDE solver
    # G_eq_all_steps          → recursive semi-analytic
    # p1 = p_ext_growth_exact(t, A_q1, params["C"], params["T_L"], params["B"])
    # p2 = p_ext_growth_exact(t, A_med, params["C"], params["T_L"], params["B"])
    # p3 = p_ext_growth_exact(t, A_q3, params["C"], params["T_L"], params["B"])
    p1 = p_ext_growth_numeric(t, A_q1, params["C"], params["T_L"], params["B"])
    p2 = p_ext_growth_numeric(t, A_med, params["C"], params["T_L"], params["B"])
    p3 = p_ext_growth_numeric(t, A_q3, params["C"], params["T_L"], params["B"])
    fig_ext = plot_extinction_quantiles(t, p1, p2, p3, params)
    fig_ext.savefig(fig_dir / "extinction_quantiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig_ext)

    # -------------------------------------------------------
    # Extinction curves using A quantiles
    # -------------------------------------------------------

    A_q = {
        "q1": A_q1,
        "median": A_med,
        "q3": A_q3
    }

    pA1 = p_ext_growth_numeric(t, A_q["q1"], params["C"], params["T_L"], params["B"])
    pA2 = p_ext_growth_numeric(t, A_q["median"], params["C"], params["T_L"], params["B"])
    pA3 = p_ext_growth_numeric(t, A_q["q3"], params["C"], params["T_L"], params["B"])

    fig_extA = plot_extinction_A_quantiles(t, pA1, pA2, pA3, params)

    fig_extA.savefig(
        fig_dir / "extinction_A_quantiles.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig_extA)

    print("Saved:", fig_dir / "extinction_A_quantiles.png")

        # ---- print extinction probabilities at t = 2.0 ----
    t_target = 2.0
    idx = np.argmin(np.abs(t - t_target))

    print("\nExtinction probability at t ≈ 2.0 days")
    print(f"t = {t[idx]:.4f}")
    print(f"pA1 (Q1 A)     = {pA1[idx]:.6f}")
    print(f"pA2 (Median A) = {pA2[idx]:.6f}")
    print(f"pA3 (Q3 A)     = {pA3[idx]:.6f}")



    # ---- Save reproducibility metadata ----
    # You can implement saving the parameters, summary statistics, and any relevant metadata to a JSON or CSV file for reproducibility.
    
    
    
    
    



if __name__ == "__main__":
    main()

