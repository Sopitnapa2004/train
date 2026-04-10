from sklearn.ensemble import IsolationForest


def detect_anomaly(df, features):
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    )

    df['anomaly'] = model.fit_predict(df[features])
    df['anomaly_flag'] = df['anomaly'].apply(lambda x: 1 if x == -1 else 0)

    return df
