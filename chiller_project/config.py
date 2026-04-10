from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR.parent / "CHILLER.xlsx"

SHEET_CONFIGS = {
    "Power": {
        "sheet_name": "Power",
        "target": "Power(kW): BUILDING6_PROCESS_CH-8",
    },
    "Ton": {
        "sheet_name": "Ton",
        "target": "Capacity(Ton): BUILDING6_PROCESS_CH-8",
    },
}
TEST_SIZE = 0.2
RANDOM_STATE = 42
