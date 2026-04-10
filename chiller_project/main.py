import pickle
from pathlib import Path

from data_loader import load_data
from preprocess import preprocess_data
from anomaly import detect_anomaly
from train import train_model
from config import SHEET_CONFIGS, TEST_SIZE, RANDOM_STATE
from utils import plot_anomaly


def train_sheet(sheet_name, target):
    print('\n=== Training sheet:', sheet_name, 'target:', target, '===')
    df = load_data(sheet_name)
    df, features = preprocess_data(df, target)
    df = detect_anomaly(df, features)
    model = train_model(df, features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    plot_anomaly(df, target)

    output_dir = Path(__file__).resolve().parent / 'models'
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / f'{sheet_name.lower()}_model.pkl'
    with model_path.open('wb') as f:
        pickle.dump(model, f)
    print('Saved model to', model_path)

    return model


def main():
    models = {}
    for key, config in SHEET_CONFIGS.items():
        model = train_sheet(config['sheet_name'], config['target'])
        models[key] = model
    return models


if __name__ == "__main__":
    main()
