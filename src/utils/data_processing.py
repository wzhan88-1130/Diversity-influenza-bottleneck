import pandas as pd


def load_s2_data(file_path, sheet_name="SupFig_1B"):
    return pd.read_excel(file_path, sheet_name=sheet_name)
