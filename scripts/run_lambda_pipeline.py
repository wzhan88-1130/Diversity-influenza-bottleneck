"""Summarize donor growth and infection rates and draw Figure S2 (left)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.inference.A_estimation import add_A_column, summarize_A
from src.inference.lambda_estimation import estimate_lambda_dpi12, summarize_lambda
from src.utils.data_processing import load_s2_data
from src.utils.plotting import plot_lambda_vs_A

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = load_s2_data(ROOT / "data" / "pbio.3003352.s007.xlsx")
    growth = estimate_lambda_dpi12(data)
    print("Growth rate summary")
    print(summarize_lambda(growth))

    params = {"B": 10.0, "C": 4.8, "T_L": 0.25}
    # Use the paper's cutoff for the denominator of the infection-rate estimate.
    stable = params["B"] * np.exp(-growth["lambda"] * params["T_L"]) > 1.05
    retained = growth.loc[stable].copy()
    print(f"Excluded {len(growth) - len(retained)} growth rate estimates.")
    print("Infection rate summary")
    print(summarize_A(add_A_column(retained, **params, drop_invalid=True)))

    output = ROOT / "results" / "figures" / "lambda_vs_A.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_lambda_vs_A(params, lambda_data=retained["lambda"])
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
