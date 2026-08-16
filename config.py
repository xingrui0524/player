"""Configuration values for the football player value prediction experiment."""

DATA_PATH = "players_22.csv"
RESULTS_DIR = "results"
TARGET = "value_eur"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

NUMERIC_FEATURES = [
    "age",
    "height_cm",
    "weight_kg",
    "overall",
    "potential",
    "wage_eur",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
]

CATEGORICAL_FEATURES = ["main_position", "preferred_foot", "work_rate"]
RAW_CATEGORICAL_FEATURES = ["player_positions", "preferred_foot", "work_rate"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
