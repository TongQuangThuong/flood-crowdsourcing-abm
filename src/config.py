"""Centralized configuration for the flood crowdsourcing DATN pipeline."""

from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------------------
SEED: int = 42
SIM_SEEDS: list[int] = [42, 102, 202, 302, 402]

# ------------------------------------------------------------------------------
# Project paths
# ------------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
GAMA_INPUTS_DIR: Path = DATA_DIR / "gama_inputs"

GAMA_PROJECT_DIR: Path = PROJECT_ROOT / "gama_project"
GAMA_INCLUDES_DIR: Path = GAMA_PROJECT_DIR / "includes"
GAMA_MODELS_DIR: Path = GAMA_PROJECT_DIR / "models"
GAMA_WS_DIR: Path = PROJECT_ROOT / ".gama_ws"

MODELS_DIR: Path = PROJECT_ROOT / "models"
CLASSICAL_MODELS_DIR: Path = MODELS_DIR / "classical"
TRANSFORMER_MODEL_DIR: Path = MODELS_DIR / "xlm_roberta_best"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
ML_RESULTS_DIR: Path = RESULTS_DIR / "ml"
SIM_LOGS_DIR: Path = RESULTS_DIR / "sim_logs"
FIGURES_DIR: Path = RESULTS_DIR / "figures"

APP_DIR: Path = PROJECT_ROOT / "app"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Data files
RAW_MESSAGES_PATH: Path = RAW_DATA_DIR / "disaster_messages.csv"
RAW_CATEGORIES_PATH: Path = RAW_DATA_DIR / "disaster_categories.csv"
VN_ZEROSHOT_PATH: Path = RAW_DATA_DIR / "vn_yagi_zeroshot_50.csv"

CLEAN_DATASET_PATH: Path = PROCESSED_DATA_DIR / "clean_dataset.csv"
TRAIN_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
PREPROCESS_STATS_PATH: Path = PROCESSED_DATA_DIR / "preprocess_stats.json"
TEST_PREDICTIONS_BEST_PATH: Path = PROCESSED_DATA_DIR / "test_predictions_best.csv"

CROWD_EVENTS_RAW_PATH: Path = GAMA_INPUTS_DIR / "crowd_events_raw.csv"
CROWD_EVENTS_ML_PATH: Path = GAMA_INPUTS_DIR / "crowd_events_ml.csv"
CROWD_EVENTS_ORACLE_PATH: Path = GAMA_INPUTS_DIR / "crowd_events_oracle.csv"
FLOOD_CURVE_MODERATE_PATH: Path = GAMA_INPUTS_DIR / "flood_curve_moderate.csv"
FLOOD_CURVE_EXTREME_PATH: Path = GAMA_INPUTS_DIR / "flood_curve_extreme.csv"

GIS_RIVER_PATH: Path = GAMA_INCLUDES_DIR / "river.shp"
GIS_DYKE_PATH: Path = GAMA_INCLUDES_DIR / "dyke.shp"
GIS_ROADS_PATH: Path = GAMA_INCLUDES_DIR / "roads.shp"
GIS_BUILDINGS_PATH: Path = GAMA_INCLUDES_DIR / "buildings.shp"
GIS_RESCUE_CENTERS_PATH: Path = GAMA_INCLUDES_DIR / "rescue_centers.shp"
GIS_DEM_PATH: Path = GAMA_INCLUDES_DIR / "dem.asc"
GIS_DEM_PRJ_PATH: Path = GAMA_INCLUDES_DIR / "dem.prj"
GIS_METADATA_PATH: Path = GAMA_INCLUDES_DIR / "gis_metadata.json"

# External GAMA Platform paths (verified on Windows host)
GAMA_HEADLESS_DIR: Path = Path(r"C:\Users\phamd\AppData\Local\Programs\Gama\headless")
GAMA_HEADLESS_BAT: Path = GAMA_HEADLESS_DIR / "gama-headless.bat"

# ------------------------------------------------------------------------------
# Multi-class 5-label taxonomy (strict life-safety priority order)
# ------------------------------------------------------------------------------
LABEL_NAMES: list[str] = [
    "help_shelter",
    "deliver_supply",
    "close_road",
    "inform_alert",
    "irrelevant",
]

SERVICE_LABELS: list[str] = [
    "help_shelter",
    "deliver_supply",
    "close_road",
    "inform_alert",
]

LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(LABEL_NAMES)}
ID_TO_LABEL: dict[int, str] = {idx: name for idx, name in enumerate(LABEL_NAMES)}

LABEL_DISPLAY_VI: dict[str, str] = {
    "help_shelter": "Cứu hộ / Trú ẩn",
    "deliver_supply": "Tiếp tế / Y tế",
    "close_road": "Đóng đường / Hạ tầng",
    "inform_alert": "Cảnh báo lũ",
    "irrelevant": "Không liên quan",
}

LABEL_BASE_PRIORITY: dict[str, int] = {
    "help_shelter": 3,
    "deliver_supply": 2,  # Elevated to 3 when medical_help == 1
    "close_road": 2,
    "inform_alert": 1,
    "irrelevant": 0,
}

# Ordered list of (label, source binary columns); first matching rule wins.
LABEL_MAPPING_RULES: list[tuple[str, list[str]]] = [
    ("help_shelter", ["search_and_rescue", "shelter", "missing_people", "refugees"]),
    ("deliver_supply", ["medical_help", "medical_products", "water", "food", "clothing"]),
    ("close_road", ["transport", "infrastructure_related", "buildings", "electricity"]),
    ("inform_alert", ["floods", "storm", "weather_related", "other_weather"]),
]

MEDICAL_ESCALATION_COL: str = "medical_help"
MEDICAL_KEYWORDS: tuple[str, ...] = (
    "medical",
    "hospital",
    "injured",
    "bleeding",
    "sick",
    "ambulance",
    "doctor",
    "medicine",
    "first aid",
)

# Dataset split ratios (stratified on label)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Zero-shot Vietnamese test set specification
VN_ZEROSHOT_PER_CLASS: int = 10
VN_ZEROSHOT_TOTAL: int = VN_ZEROSHOT_PER_CLASS * len(LABEL_NAMES)

# ------------------------------------------------------------------------------
# GAMA event stream contract (used in Phase 2 & verification)
# ------------------------------------------------------------------------------
NUM_GAMA_EVENTS: int = 300
GAMA_EVENT_COLUMNS: list[str] = [
    "event_id",
    "minute",
    "service_type",
    "true_label",
    "priority",
    "confidence",
    "target_x",
    "target_y",
    "is_false_alarm",
    "is_misclassified",
]

# ------------------------------------------------------------------------------
# GIS configuration: Phuc Xa - Phuc Tan - Chuong Duong Do (Hong Ha ward, Hanoi)
# ------------------------------------------------------------------------------
CRS_WGS84: str = "EPSG:4326"
CRS_UTM: str = "EPSG:32648"  # WGS 84 / UTM zone 48N (meters)

BBOX_WGS84: dict[str, float] = {
    "lat_min": 21.0260,
    "lat_max": 21.0500,
    "lon_min": 105.8430,
    "lon_max": 105.8700,
}

DEM_CELLSIZE_M: float = 25.0
DEM_NODATA: float = -9999.0
DYKE_MIN_ELEV_M: float = 13.50
DYKE_BUFFER_M: float = 30.0
RIVER_MAX_ELEV_M: float = 6.00
OUTSIDE_DYKE_ELEV_RANGE_M: tuple[float, float] = (7.50, 11.20)
INSIDE_DYKE_MIN_ELEV_M: float = 11.80

MIN_BUILDING_AREA_M2: float = 20.0
MAX_BUILDINGS: int = 2400
TARGET_MAX_ROAD_SEGMENTS: int = 700
NUM_CRITICAL_ROADS: int = 3
NUM_RESCUE_CENTERS: int = 5

ALLOWED_HIGHWAYS: list[str] = [
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified",
    "primary_link",
    "secondary_link",
    "tertiary_link",
]

# ------------------------------------------------------------------------------
# Hydrograph flood curves (225 minutes, peak held from minute 195 to 225)
# ------------------------------------------------------------------------------
SIM_TOTAL_MINUTES: int = 225
FLOOD_PEAK_MINUTE: int = 195
FLOOD_CURVE_SPECS: dict[str, dict[str, float]] = {
    "moderate": {"start_m": 7.50, "peak_m": 10.40},
    "extreme": {"start_m": 8.20, "peak_m": 11.30},
}


def ensure_directories() -> None:
    """Create all standard project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        GAMA_INPUTS_DIR,
        GAMA_INCLUDES_DIR,
        GAMA_MODELS_DIR,
        CLASSICAL_MODELS_DIR,
        TRANSFORMER_MODEL_DIR,
        ML_RESULTS_DIR,
        SIM_LOGS_DIR,
        FIGURES_DIR,
        APP_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
