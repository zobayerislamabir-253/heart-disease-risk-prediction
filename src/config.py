from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "heart.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_CANDIDATES = ("TenYearCHD", "target")
