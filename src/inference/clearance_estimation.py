import numpy as np
import pandas as pd


def estimate_clearance_half_life(df, infection_type="Inoculated"):
    """
    Estimate infectious titer half-life from dpi 2–4 decline phase.
    Assumes exponential decay between dpi 2 and 4.
    """

    df = df[df["type"] == infection_type].copy()
    results = []

    for animal in df["animal.number"].unique():

        sub = df[df["animal.number"] == animal]

        v2 = sub[sub["dpi"] == 2]
        v3 = sub[sub["dpi"] == 3]
        v4 = sub[sub["dpi"] == 4]

        # require dpi 2,3,4 present
        if len(v2)==1 and len(v3)==1 and len(v4)==1:

            log2 = v2["titer"].values[0]
            log3 = v3["titer"].values[0]
            log4 = v4["titer"].values[0]

            # require monotonic decline
            if log2 > log3 > log4:

                # fit slope across dpi 2,3,4
                x = np.array([2,3,4])
                y = np.array([log2,log3,log4])

                slope_log10 = np.polyfit(x, y, 1)[0]

                # convert to natural decay rate
                k = -slope_log10 * np.log(10)

                if k > 0:
                    t_half_days = np.log(2) / k
                    results.append({
                        "animal": animal,
                        "k_per_day": float(k),
                        "t_half_hours": float(t_half_days * 24)
                    })

    return pd.DataFrame(results)


def summarize_half_life(df_half):
    q1 = df_half["t_half_hours"].quantile(0.25)
    q3 = df_half["t_half_hours"].quantile(0.75)

    return {
        "median_hours": float(df_half["t_half_hours"].median()),
        "q1_hours": float(q1),
        "q3_hours": float(q3),
        "iqr_hours": float(q3 - q1),
        "n": int(len(df_half))
    }