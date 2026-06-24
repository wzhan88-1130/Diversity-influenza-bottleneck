import pandas as pd


def load_s2_data(file_path, sheet_name="SupFig_1B"):
    return pd.read_excel(file_path, sheet_name=sheet_name)


def filter_early_phase(df,
                       infection_type="Inoculated",
                       dpi_points=(1, 2, 3)):

    df = df[df["type"] == infection_type]
    df = df[df["dpi"].isin(dpi_points)]
    return df