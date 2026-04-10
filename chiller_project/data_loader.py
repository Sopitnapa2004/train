import pandas as pd

from config import FILE_PATH


def load_data(sheet_name):
    df = pd.read_excel(FILE_PATH, sheet_name=sheet_name)
    df.columns = [str(c).replace('\n', ' ').strip() for c in df.columns]
    return df
