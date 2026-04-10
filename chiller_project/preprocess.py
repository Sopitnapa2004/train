import pandas as pd


def preprocess_data(df, target):
    if 'name' in df.columns:
        df['name'] = pd.to_datetime(df['name'], errors='coerce')
        df = df.dropna(subset=['name']).set_index('name')

    feature_cols = [c for c in df.columns if c != target]
    if not feature_cols:
        raise ValueError('No feature columns available for preprocessing.')

    df = df.dropna(subset=feature_cols + [target]).copy()

    hvac_power = [c for c in df.columns if 'HVAC' in c and 'Power' in c]
    proc_power = [c for c in df.columns if 'PROCESS' in c and 'Power' in c]
    hvac_capacity = [c for c in df.columns if 'HVAC' in c and 'Capacity' in c]
    proc_capacity = [c for c in df.columns if 'PROCESS' in c and 'Capacity' in c]
    hvac_ton = [c for c in df.columns if 'HVAC' in c and 'Ton' in c]
    proc_ton = [c for c in df.columns if 'PROCESS' in c and 'Ton' in c]

    derived_features = []
    if hvac_power and proc_power and hvac_capacity and proc_capacity:
        df['HVAC_EFF'] = df[hvac_power].sum(axis=1) / df[hvac_capacity].sum(axis=1)
        df['PROC_EFF'] = df[proc_power].sum(axis=1) / df[proc_capacity].sum(axis=1)
        df['TOTAL_LOAD'] = df[hvac_capacity].sum(axis=1) + df[proc_capacity].sum(axis=1)
        derived_features = ['HVAC_EFF', 'PROC_EFF', 'TOTAL_LOAD']
    elif hvac_ton and proc_ton:
        df['HVAC_SUM'] = df[hvac_ton].sum(axis=1)
        df['PROC_SUM'] = df[proc_ton].sum(axis=1)
        df['TOTAL_LOAD'] = df[hvac_ton].sum(axis=1) + df[proc_ton].sum(axis=1)
        derived_features = ['HVAC_SUM', 'PROC_SUM', 'TOTAL_LOAD']
    else:
        df['TOTAL_LOAD'] = df[feature_cols].sum(axis=1)
        derived_features = ['TOTAL_LOAD']

    df = df.sort_index()
    df['lag1'] = df[target].shift(1)
    df['lag2'] = df[target].shift(2)
    df['rolling_mean'] = df[target].rolling(3).mean()

    df = df.dropna()

    features = [c for c in feature_cols if c != target] + derived_features + [
        'lag1', 'lag2', 'rolling_mean'
    ]
    features = [c for c in features if c != target]

    return df, features
