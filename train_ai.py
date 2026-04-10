import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

FILE_PATH = Path(__file__).resolve().parent / "CHILLER.xlsx"
SHEET_CONFIGS = {
    "Power": {
        "sheet_name": "Power",
        "target": "Power(kW): BUILDING6_PROCESS_CH-8",
        "model_name": "power_model.pkl",
    },
    "Ton": {
        "sheet_name": "Ton",
        "target": "Capacity(Ton): BUILDING6_PROCESS_CH-8",
        "model_name": "ton_model.pkl",
    },
}
TEST_SIZE = 0.2
RANDOM_STATE = 42
CONTAMINATION = 0.05


def load_data(sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(FILE_PATH, sheet_name=sheet_name)
    df.columns = [str(c).replace("\n", " ").strip() for c in df.columns]
    return df


def preprocess_data(df: pd.DataFrame, target: str):
    if "name" in df.columns:
        df["name"] = pd.to_datetime(df["name"], errors="coerce")
        df = df.dropna(subset=["name"]).set_index("name")

    df = df.dropna(subset=[target]).copy()

    feature_cols = [c for c in df.select_dtypes(include=["number"]).columns if c != target]
    if not feature_cols:
        raise ValueError(f"No numeric features found for target {target}.")

    hvac_power = [c for c in feature_cols if "HVAC" in c and "Power" in c]
    proc_power = [c for c in feature_cols if "PROCESS" in c and "Power" in c]
    hvac_capacity = [c for c in feature_cols if "HVAC" in c and "Capacity" in c]
    proc_capacity = [c for c in feature_cols if "PROCESS" in c and "Capacity" in c]
    hvac_ton = [c for c in feature_cols if "HVAC" in c and "Ton" in c]
    proc_ton = [c for c in feature_cols if "PROCESS" in c and "Ton" in c]

    derived_features = []
    if hvac_power and proc_power and hvac_capacity and proc_capacity:
        df["HVAC_EFF"] = df[hvac_power].sum(axis=1) / df[hvac_capacity].sum(axis=1)
        df["PROC_EFF"] = df[proc_power].sum(axis=1) / df[proc_capacity].sum(axis=1)
        df["TOTAL_LOAD"] = df[hvac_capacity].sum(axis=1) + df[proc_capacity].sum(axis=1)
        derived_features = ["HVAC_EFF", "PROC_EFF", "TOTAL_LOAD"]
    elif hvac_power and proc_power:
        df["TOTAL_LOAD"] = df[hvac_power].sum(axis=1) + df[proc_power].sum(axis=1)
        derived_features = ["TOTAL_LOAD"]
    elif hvac_ton and proc_ton:
        df["HVAC_SUM"] = df[hvac_ton].sum(axis=1)
        df["PROC_SUM"] = df[proc_ton].sum(axis=1)
        df["TOTAL_LOAD"] = df[hvac_ton].sum(axis=1) + df[proc_ton].sum(axis=1)
        derived_features = ["HVAC_SUM", "PROC_SUM", "TOTAL_LOAD"]
    elif hvac_capacity and proc_capacity:
        df["TOTAL_LOAD"] = df[hvac_capacity].sum(axis=1) + df[proc_capacity].sum(axis=1)
        derived_features = ["TOTAL_LOAD"]
    else:
        df["TOTAL_LOAD"] = df[feature_cols].sum(axis=1)
        derived_features = ["TOTAL_LOAD"]

    df = df.sort_index()
    df["lag1"] = df[target].shift(1)
    df["lag2"] = df[target].shift(2)
    df["rolling_mean"] = df[target].rolling(3).mean()

    df = df.dropna()

    features = [c for c in feature_cols if c != target] + derived_features + ["lag1", "lag2", "rolling_mean"]
    features = [c for c in features if c != target]
    return df, features


def detect_anomaly(df: pd.DataFrame, features):
    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )
    df["anomaly"] = model.fit_predict(df[features])
    df["anomaly_flag"] = (df["anomaly"] == -1).astype(int)
    return df


def train_model(df: pd.DataFrame, features, target: str):
    df_normal = df[df["anomaly_flag"] == 0]
    X = df_normal[features]
    y = df_normal[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        shuffle=False,
        random_state=RANDOM_STATE,
    )

    model = XGBRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"R2: {r2_score(y_test, y_pred):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    return model


def save_model(model, model_name: str):
    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / model_name
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print("Saved model to", path)
    return path


def train_sheet(sheet_key: str, config: dict):
    print(f"\n=== Training {sheet_key} sheet ===")
    df = load_data(config["sheet_name"])
    df, features = preprocess_data(df, config["target"])
    df = detect_anomaly(df, features)
    model = train_model(df, features, config["target"])
    save_model(model, config["model_name"])


def main():
    for sheet_key, config in SHEET_CONFIGS.items():
        train_sheet(sheet_key, config)


if __name__ == "__main__":
    main()
