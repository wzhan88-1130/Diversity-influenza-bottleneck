import numpy as np
import pandas as pd


def compute_A_from_lambda(lambda_val: float, B: float, C: float, T_L: float, eps: float = 1e-8) -> float:
    """
    Compute A from lambda using:
        A = (lambda + C) / (B * exp(-lambda*T_L) - 1)

    Returns np.nan if denominator is too close to 0 (instability).
    """
    denom = B * np.exp(-lambda_val * T_L) - 1.0
    if abs(denom) < eps:
        return np.nan
    return float((lambda_val + C) / denom)


def add_A_column(lambda_df: pd.DataFrame, B: float, C: float, T_L: float,
                 drop_invalid: bool = True) -> pd.DataFrame:
    """
    Approach 6: propagate the full lambda distribution to an A distribution.
    Expects lambda_df has a column named 'lambda' (per day).
    """
    out = lambda_df.copy()
    out["A"] = out["lambda"].apply(lambda x: compute_A_from_lambda(float(x), B=B, C=C, T_L=T_L))

    if drop_invalid:
        out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["A"])

    return out

def lambda_quantiles(lambda_df: pd.DataFrame) -> dict:
    """
    Approach 7: Q1/median/Q3 lambda values.
    """
    q1 = lambda_df["lambda"].quantile(0.25)
    q3 = lambda_df["lambda"].quantile(0.75)
    return {
        "q1": float(q1),
        "median": float(lambda_df["lambda"].median()),
        "q3": float(q3),
    }


def summarize_A(A_df: pd.DataFrame) -> dict:
    """
    Robust summary of A distribution (median + IQR).
    Also prints debugging table: animal ID | A
    """

    print("\nEstimated infection rates A (debug table):")
    print("animal ID | A (day^-1)")
    print("-----------------------")

    for _, row in A_df.iterrows():
        animal = row["animal"]
        A_val = row["A"]
        print(f"{animal:9} | {A_val:10.4f}")

    q1 = A_df["A"].quantile(0.25)
    q3 = A_df["A"].quantile(0.75)

    return {
        "median": float(A_df["A"].median()),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "n": int(len(A_df))
    }

