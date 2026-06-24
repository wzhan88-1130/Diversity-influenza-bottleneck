import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def detect_outliers_iqr(lambda_df):

    q1 = lambda_df["lambda"].quantile(0.25)
    q3 = lambda_df["lambda"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = lambda_df[
        (lambda_df["lambda"] < lower) |
        (lambda_df["lambda"] > upper)
    ]

    return {
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "outliers": outliers
    }
# This gives: statistically robust threshold, 
# defensible filtering rule for manuscript


def estimate_lambda_dpi12(df, infection_type="Inoculated"):
    """
    Estimate lambda using only dpi = 1 and 2.
    lambda = ln(10) * (log10 V(2) - log10 V(1))
    """

    df = df[df["type"] == infection_type].copy()

    results = []

    for animal in df["animal.number"].unique():

        sub = df[df["animal.number"] == animal]

        # get dpi 1 and 2 rows
        v1 = sub[sub["dpi"] == 1]
        v2 = sub[sub["dpi"] == 2]

        if len(v1) == 1 and len(v2) == 1:

            logV1 = v1["titer"].values[0]
            logV2 = v2["titer"].values[0]

            slope_log10 = logV2 - logV1
            lambda_nat = slope_log10 * np.log(10)

            results.append({
                "animal": animal,
                "lambda": float(lambda_nat)
            })

    return pd.DataFrame(results)

# This is a simple, transparent method that uses only the first two time points.
# It is less precise than the full exponential fit, but it is more robust to noise and
# 
def summarize_lambda(lambda_df):

    lambda_df = lambda_df[lambda_df["lambda"] > 0].copy()

    print("\nEstimated growth rates (debug table):")
    print("animal ID | lambda (day^-1) | doubling time (hours)")
    print("-----------------------------------------------")

    for _, row in lambda_df.iterrows():

        animal = row["animal"]
        lam = row["lambda"]

        doubling_hours = np.log(2) / lam * 24

        print(f"{animal:9} | {lam:15.4f} | {doubling_hours:18.2f}")

    q1 = lambda_df["lambda"].quantile(0.25)
    q3 = lambda_df["lambda"].quantile(0.75)

    return {
        "median": float(lambda_df["lambda"].median()),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "n": len(lambda_df)
    }