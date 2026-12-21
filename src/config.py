"""Project configuration, paths, and constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "tripadvisor_reviews.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

ID_COLUMN = "user_id"
FEATURE_COLUMNS = [
    "avg_museum_rating",
    "avg_park_rating",
    "avg_restaurant_rating",
    "avg_nightlife_rating",
]
FEATURE_LABELS = {
    "avg_museum_rating": "Museum Rating",
    "avg_park_rating": "Park Rating",
    "avg_restaurant_rating": "Restaurant Rating",
    "avg_nightlife_rating": "Nightlife Rating",
}

RANDOM_STATE = 42
IF_CONTAMINATION_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
IF_N_ESTIMATORS_GRID = [50, 100, 200, 300]
IF_BEST_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.05,
    "max_samples": "auto",
    "random_state": RANDOM_STATE,
}

DBSCAN_MIN_SAMPLES_GRID = [4, 5, 6, 8, 10]
DBSCAN_EPS_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
DBSCAN_BEST_PARAMS = {
    "eps": 1.0,
    "min_samples": 5,
    "metric": "euclidean",
}
