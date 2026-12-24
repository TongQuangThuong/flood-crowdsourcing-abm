"""Centralized configuration for the Hue flood crowdsourcing DATN pipeline (V2.1).

Study area:
  Central downstream Perfume River (Song Huong), Hue City, Vietnam
  WGS84 bbox: 16.4600-16.4900 N, 107.5760-107.6060 E (~3.20 x 3.32 km, EPSG:32648)
  Northern bound (16.4900 N) encloses the entire northern tip of Con Hen (~16.48868 N).

All model parameters record their value, unit, and source or modeling rationale
for transparency and reproducibility (Plan V2.1, Section 1.2 & Section 5).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------------------
SEED: int = 42  # Fixed split seed for Figure Eight train/val/test (Phase 1)
SIM_SEEDS: list[int] = [42, 102, 202, 302, 402]  # 5 paired experiment seeds (Phase 4)

# ------------------------------------------------------------------------------
# Project paths
# ------------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
ARCHIVE_HANOI_GIS_DIR: Path = DATA_DIR / "archive_hanoi_gis"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
GIS_CACHE_DIR: Path = RAW_DATA_DIR / "gis_cache"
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
EVENT_AUDIT_DIR: Path = RESULTS_DIR / "event_audit"
SIM_LOGS_DIR: Path = RESULTS_DIR / "sim_logs"
SIM_LOGS_PHASE4_DIR: Path = RESULTS_DIR / "sim_logs_phase4"
PHASE4_RESULTS_DIR: Path = RESULTS_DIR / "phase4"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
RUN_MANIFEST_PATH: Path = RESULTS_DIR / "run_manifest.csv"
RUN_MANIFEST_PHASE4_PATH: Path = RESULTS_DIR / "run_manifest_phase4.csv"
PHASE4_BATCH_LOG_PATH: Path = RESULTS_DIR / "phase4_batch.log"

APP_DIR: Path = PROJECT_ROOT / "app"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Data files (ML & footprints)
RAW_MESSAGES_PATH: Path = RAW_DATA_DIR / "disaster_messages.csv"
RAW_CATEGORIES_PATH: Path = RAW_DATA_DIR / "disaster_categories.csv"
VN_ZEROSHOT_PATH: Path = RAW_DATA_DIR / "vn_hue_zeroshot_50.csv"

CLEAN_DATASET_PATH: Path = PROCESSED_DATA_DIR / "clean_dataset.csv"
TRAIN_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
PREPROCESS_STATS_PATH: Path = PROCESSED_DATA_DIR / "preprocess_stats.json"
BUILDINGS_FOOTPRINTS_PATH: Path = PROCESSED_DATA_DIR / "buildings_footprints_hue.csv"
DEM_RAW_BACKUP_PATH: Path = PROCESSED_DATA_DIR / "dem_fabdem_raw_25m.asc"
TEST_PREDICTIONS_BEST_PATH: Path = PROCESSED_DATA_DIR / "test_predictions_best.csv"

# Flood hydrographs & official bulletins (shared across TH1, TH2, Oracle)
FLOOD_SCENARIOS: tuple[str, ...] = ("oct2025", "nov2023")
FLOOD_CURVE_OCT2025_PATH: Path = GAMA_INPUTS_DIR / "flood_curve_oct2025.csv"
FLOOD_CURVE_NOV2023_PATH: Path = GAMA_INPUTS_DIR / "flood_curve_nov2023.csv"
OFFICIAL_BULLETINS_OCT2025_PATH: Path = GAMA_INPUTS_DIR / "official_bulletins_oct2025.csv"
OFFICIAL_BULLETINS_NOV2023_PATH: Path = GAMA_INPUTS_DIR / "official_bulletins_nov2023.csv"

FLOOD_CURVE_PATHS: dict[str, Path] = {
    "oct2025": FLOOD_CURVE_OCT2025_PATH,
    "nov2023": FLOOD_CURVE_NOV2023_PATH,
}
OFFICIAL_BULLETINS_PATHS: dict[str, Path] = {
    "oct2025": OFFICIAL_BULLETINS_OCT2025_PATH,
    "nov2023": OFFICIAL_BULLETINS_NOV2023_PATH,
}

# Standardized Hue GIS layers in gama_project/includes/ (EPSG:32648)
GIS_RIVER_PATH: Path = GAMA_INCLUDES_DIR / "river.shp"
GIS_ROADS_PATH: Path = GAMA_INCLUDES_DIR / "roads.shp"
GIS_BUILDINGS_PATH: Path = GAMA_INCLUDES_DIR / "buildings.shp"
GIS_RESCUE_CENTERS_PATH: Path = GAMA_INCLUDES_DIR / "rescue_centers.shp"
GIS_DEM_PATH: Path = GAMA_INCLUDES_DIR / "dem.asc"
GIS_DEM_PRJ_PATH: Path = GAMA_INCLUDES_DIR / "dem.prj"
GIS_METADATA_PATH: Path = GAMA_INCLUDES_DIR / "gis_metadata.json"
GIS_OVERVIEW_FIGURE_PATH: Path = FIGURES_DIR / "gis_00_hue_study_area_overview.png"

# External GAMA Platform paths (verified on Windows host: GAMA 2025.06.4)
GAMA_HEADLESS_DIR: Path = Path(os.environ.get(
    "GAMA_HEADLESS_DIR", Path.home() / "AppData" / "Local" / "Programs" / "Gama" / "headless"
))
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

# Proposed operational dispatch priority tiers (0..3); modeling assumption
LABEL_BASE_PRIORITY: dict[str, int] = {
    "help_shelter": 3,
    "deliver_supply": 2,  # Elevated to 3 when medical_help == 1 or medical emergency keyword matches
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

# Dataset split ratios (stratified on label, seed=42)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Zero-shot Vietnamese auxiliary test set specification (Hue flood context, synthetic)
VN_ZEROSHOT_PER_CLASS: int = 10
VN_ZEROSHOT_TOTAL: int = VN_ZEROSHOT_PER_CLASS * len(LABEL_NAMES)
VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT: int = 5
VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT: int = 6

# ------------------------------------------------------------------------------
# GIS configuration: Central downstream Perfume River, Hue City (EPSG:32648)
# ------------------------------------------------------------------------------
CRS_WGS84: str = "EPSG:4326"
CRS_UTM: str = "EPSG:32648"  # WGS 84 / UTM zone 48N (meters)

BBOX_WGS84: dict[str, float] = {
    "lat_min": 16.4600,
    "lat_max": 16.4900,  # Covers northern tip of Con Hen (~16.48868 N)
    "lon_min": 107.5760,
    "lon_max": 107.6060,
}
ROAD_QUERY_BUFFER_DEG: float = 0.003  # Buffer on all 4 edges for road connectivity

# Spatial subzones (mutually exclusive land clusters inside bbox)
SUBZONES: tuple[str, ...] = (
    "con_hen",
    "dong_ba_gia_hoi",
    "phu_hoi_vy_da",
    "citadel_high",
)

# Key verified OSM feature IDs in Hue study area
OSM_IDS_HUE: dict[str, int] = {
    "song_huong_rel": 2393612,
    "song_dong_ba_rel": 21657732,
    "con_hen_island_way": 52656963,
    "con_hen_south_branch_way": 52656964,
    "phu_luu_bridge_way": 173157611,
    "dap_da_way": 39419049,
    "dong_ba_market_way": 161714451,
    "chuong_duong_way": 39419268,
    "nguyen_cong_tru_way": 39418911,
}

# DEM & hydro-connectivity parameters (FABDEM V1-2)
DEM_CELLSIZE_M: float = 25.0  # meters; resampled bilinear from ~30 m FABDEM V1-2
DEM_NODATA: float = -9999.0
RIVER_CARVE_MAX_ELEV_M: float = 0.50  # meters; only identified connected river cells carved <= 0.50 m
MIN_WATER_BODY_AREA_M2: float = 5000.0  # m^2 threshold for secondary natural=water / riverbank
MAX_ISLAND_RIVER_OVERLAP_M2: float = 1.0  # m^2 QC assertion for Song Huong vs Con Hen island

# Building footprint filtering & 50 m clustering parameters (Benchmark: KET_QUA.md)
BUILDING_SIMPLIFY_TOL_M: float = 0.6  # meters (topology-preserving simplify)
MIN_BUILDING_AREA_M2: float = 20.0  # m^2 minimum valid footprint area
MAX_BUILDING_ROAD_DIST_M: float = 220.0  # meters max distance to dry connected road network
MAX_BUILDING_RIVER_OVERLAP_RATIO: float = 0.30  # drop if >30% area overlaps water
BUILDING_CLUSTER_CELL_M: float = 50.0  # meters; 50 m clustering grid within subzone
BUILDING_CLUSTER_ELEV_SPLIT_M: float = 1.20  # meters; split 50 m cell if elevation spread exceeds threshold
CON_HEN_MIN_CLUSTERS_WARN: int = 80  # QC floor from Plan Section 6 & KET_QUA.md

# Road network & bridge passability scenario parameters (Kim Long gauge scale, meters)
ALLOWED_HIGHWAYS: list[str] = [
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
]
ROAD_MAX_MERGE_LEN_M: float = 200.0  # max length when merging straight degree-2 vertices
NUM_CRITICAL_ROADS: int = 4  # Dap Da, Phu Luu, Chuong Duong, Nguyen Cong Tru
NUM_RESCUE_CENTERS: int = 6  # 6 public facilities across both riverbanks
RESCUE_CENTER_CAPACITY_MIN: int = 180  # people per center (scenario assumption)
RESCUE_CENTER_CAPACITY_MAX: int = 300  # people per center (scenario assumption)

ROAD_PASS_LEVEL_RULES_M: dict[str, float] = {
    "dap_da": 2.05,  # Kim Long gauge scale (m); scenario parameter
    "phu_luu": 3.65,  # Phu Luu bridge/approach (m); scenario parameter
    "high_bridge": 6.50,  # Truong Tien, Phu Xuan, Gia Hoi, Dong Ba bridges (m); scenario parameter
    "surface_road_depth_threshold": 0.35,  # Added to p25 DEM along surface road segment (m)
}

# ------------------------------------------------------------------------------
# Simulation window & Kim Long hydrological station flood curves
# ------------------------------------------------------------------------------
SIM_START_HOUR_VN: int = 5  # 05:00 local time (UTC+7)
SIM_END_HOUR_VN: int = 20  # 20:00 local time (UTC+7)
SIM_TOTAL_MINUTES: int = 900  # 15 hours (minute 0..900 -> 901 rows)
SIM_STEP_MINUTES: int = 3  # 3-minute GAMA step
SIM_TOTAL_STEPS: int = SIM_TOTAL_MINUTES // SIM_STEP_MINUTES  # 300 steps
SIM_LOG_ROWS: int = SIM_TOTAL_STEPS + 1  # 301 logged ticks (cycle 0..300)

# Kim Long flood alarm thresholds (m, Hon Dau national vertical datum)
KIM_LONG_ALARM_LEVELS_M: dict[str, float] = {
    "BD1": 1.00,
    "BD2": 2.00,
    "BD3": 3.50,
}

# Observed Kim Long gauge knots (minute relative to 05:00 of simulation day, water level in m)
# Separate PCHIP interpolation per event; out-of-window knots used before clipping to [0, 900].
KIM_LONG_KNOTS: dict[str, list[dict[str, Any]]] = {
    "oct2025": [
        {
            "local_time": "2025-10-27T05:00+07:00",
            "minute": 0,
            "water_level_m": 2.91,
            "source_label": "Trực ban PCTT",
            "source_url": "https://phongchongthientai.mard.gov.vn/Pages/bao-cao-nhanh-cong-tac-truc-ban-pctt-ngay-26-10-2025.aspx",
        },
        {
            "local_time": "2025-10-27T08:00+07:00",
            "minute": 180,
            "water_level_m": 3.75,
            "source_label": "Báo Văn Hóa",
            "source_url": "https://baovanhoa.vn/doi-song/song-huong-vuot-bao-dong-3-nhieu-noi-tai-hue-phai-di-chuyen-bang-ghe-177206.html",
        },
        {
            "local_time": "2025-10-27T11:00+07:00",
            "minute": 360,
            "water_level_m": 4.30,
            "source_label": "VTV",
            "source_url": "https://vtv.vn/du-bao-lu-lich-su-tren-cac-song-tai-thanh-pho-hue-100251027142745514.htm",
        },
        {
            "local_time": "2025-10-27T20:00+07:00",
            "minute": 900,
            "water_level_m": 5.05,
            "source_label": "Bản tin lũ, trang 1",
            "source_url": "https://cdn.thuvienphapluat.vn/phap-luat/2022-2/LVPD/nam-2025/ngap-lut-28-10.pdf#page=1",
        },
    ],
    "nov2023": [
        {
            "local_time": "2023-11-14T19:00+07:00",
            "minute": -600,
            "water_level_m": 2.34,
            "source_label": "VTC News",
            "source_url": "https://baomoi.com/lu-tren-cac-song-o-thua-thien-hue-quang-nam-co-the-dat-dinh-trong-6-12-gio-toi-c47529548.epi",
        },
        {
            "local_time": "2023-11-15T06:00+07:00",
            "minute": 60,
            "water_level_m": 3.99,
            "source_label": "Trực ban PCTT",
            "source_url": "https://phongchongthientai.mard.gov.vn/Pages/bao-cao-nhanh-cong-tac-truc-ban-pctt-ngay-14-11-2023.aspx",
        },
        {
            "local_time": "2023-11-15T08:00+07:00",
            "minute": 180,
            "water_level_m": 4.21,
            "source_label": "Huế Ngày Nay",
            "source_url": "https://huengaynay.vn/chinh-tri-xa-hoi/canh-bao-ngap-lut-keo-dai-de-phong-lu-quet-sat-lo-dat-134940.html",
        },
        {
            "local_time": "2023-11-15T17:00+07:00",
            "minute": 720,
            "water_level_m": 4.34,
            "source_label": "Sách trắng PCTT 2023, trang 73",
            "source_url": "https://phongchongthientai.mard.gov.vn/FileUpload/2024-05/Hpk9nDyULkuEzfd500.%20S%C3%A1ch%20tr%E1%BA%AFng%20n%C4%83m%202023%20%28full%29.pdf#page=73",
        },
        {
            "local_time": "2023-11-16T01:00+07:00",
            "minute": 1200,
            "water_level_m": 3.66,
            "source_label": "VietnamNet",
            "source_url": "https://vietnamnet.vn/mien-trung-doi-mat-to-hop-thien-tai-mua-lu-lon-con-dien-bien-kho-luong-2215378.html",
        },
    ],
}

# Vertical datum sensitivity offsets (m) for Phase 4 sensitivity analysis
WATER_LEVEL_OFFSETS_M: list[float] = [-0.30, 0.0, 0.30]

# ------------------------------------------------------------------------------
# Population, agent forces, crowd stream, triage, and JRC/Parker parameters
# (Documented here in Phase 1; consumed by Phase 2-4 modules)
# ------------------------------------------------------------------------------
SIM_MODES: tuple[str, ...] = (
    "case1_official_only",
    "with_cs_ml",
    "with_cs_oracle",
)

# NSO 2024 Midterm Population & Housing Census, Table 4 (Thua Thien Hue)
# Largest-remainder apportionment to 1,000 representative households (7+ capped at 7 -> 3,656 people)
HOUSEHOLD_SIZE_COUNTS_1000: dict[int, int] = {
    1: 121,
    2: 153,
    3: 164,
    4: 263,
    5: 164,
    6: 80,
    7: 55,
}
NB_HOUSEHOLDS: int = 1000
NB_SIMULATED_PEOPLE: int = sum(k * v for k, v in HOUSEHOLD_SIZE_COUNTS_1000.items())  # 3656
NB_VULNERABLE_HOUSEHOLDS: int = 15  # Do not self-report SOS; discovered via neighbors/patrol

# Fixed response forces across TH1, TH2, and Oracle (equal-resource controlled design)
NB_OFFICIALS: int = 40
NB_OFFICIAL_BOAT_TEAMS: int = 16
NB_CONTRIBUTORS: int = 60
P_ACCEPT_SERVICE: float = 0.80  # Contract Net acceptance probability for Contributors
NON_REACTING_RATE: float = 0.10  # Warning hesitation assumption (may react when seeing direct hazard)

# Crowd event stream & dispatch parameters (Phase 2 & 3)
CANDIDATE_REPORTS_PER_SCENARIO: int = 360  # Stratified synthetic report volume per flood & seed
# At 05:00 the age of an existing incident is unknown. Spread initial urgent
# observations over two hours (modelling assumption), then add the usual delay.
INITIAL_URGENT_OBSERVATION_WINDOW_MIN: int = 120
CROWD_BASE_DELAY_MIN_RANGE: tuple[int, int] = (6, 45)  # from reportability (initial incidents: observation)
CROWD_DELAY_PROFILES_MIN: dict[str, tuple[int, int]] = {
    "fast": (3, 20),  # Sensitivity: faster reporting / lower congestion (min)
    "base": CROWD_BASE_DELAY_MIN_RANGE,  # Baseline reporting delay (6-45 min)
    "slow": (15, 90),  # Sensitivity: congested telecom / delayed social media triage (min)
}
SENSITIVITY_SEEDS: list[int] = [42, 102, 202]  # 3 paired seeds for Phase 4 offset & delay sensitivity
GAMA_VERSION: str = "2025.06.4"

# Phase 4 full experiment matrix configuration (118 runs total: 30 baseline + 88 sensitivity)
SENSITIVITY_FLOOD: str = "oct2025"
SENSITIVITY_OFFSET_SEEDS: list[int] = list(SENSITIVITY_SEEDS)  # 3 paired seeds [42, 102, 202]
SENSITIVITY_DELAY_SEEDS: list[int] = list(SENSITIVITY_SEEDS)  # 3 paired seeds [42, 102, 202]
SENSITIVITY_CONTRIBUTORS_SEEDS: list[int] = list(SIM_SEEDS)  # 5 paired seeds [42, 102, 202, 302, 402]
SENSITIVITY_P_ACCEPT_SEEDS: list[int] = list(SIM_SEEDS)  # 5 paired seeds [42, 102, 202, 302, 402]
SENSITIVITY_CONTRIBUTORS_VALUES: list[int] = [0, 30, 60, 100, 140]
SENSITIVITY_P_ACCEPT_VALUES: list[float] = [0.40, 0.60, 0.80, 1.00]
SENSITIVITY_DELAY_PROFILES: tuple[str, ...] = ("fast", "base", "slow")

SIM_LOG_FILENAMES: tuple[str, ...] = (
    "timeseries.csv",
    "missions.csv",
    "zone_summary.csv",
    "incident_log.csv",
    "household_log.csv",
)

SIM_FIGURE_PATHS: dict[str, Path] = {
    "sim_01": FIGURES_DIR / "sim_01_human_safety_oct2025.png",
    "sim_02": FIGURES_DIR / "sim_02_human_safety_nov2023.png",
    "sim_03": FIGURES_DIR / "sim_03_awareness_and_critical_stakes.png",
    "sim_04": FIGURES_DIR / "sim_04_economic_damage_jrc.png",
    "sim_05": FIGURES_DIR / "sim_05_movable_assets_saved_by_zone.png",
    "sim_06": FIGURES_DIR / "sim_06_field_response_and_ml_errors.png",
    "sim_07": FIGURES_DIR / "sim_07_sensitivity_contributors_and_p_accept.png",
    "sim_08": FIGURES_DIR / "sim_08_sensitivity_datum_offset.png",
}

PHASE4_MANIFEST_COLUMNS: list[str] = [
    # All 36 Phase 3 run_manifest.csv columns preserved in identical order
    "run_id",
    "phase",
    "sim_mode",
    "flood_scenario",
    "sim_seed",
    "water_level_offset_m",
    "delay_profile",
    "scenario_dir",
    "nb_households",
    "nb_officials",
    "nb_official_boats",
    "nb_contributors",
    "p_accept_service",
    "enable_crowd_channel",
    "light_display_mode",
    "price_base_year",
    "struct_max_vnd_m2",
    "content_max_vnd_m2",
    "volunteer_prep_bonus_per_min",
    "gama_version",
    "model_path",
    "inputs_dir",
    "output_dir",
    "wall_elapsed_s",
    "danger_person_minutes",
    "safe_pct",
    "sheltered_pct",
    "safe_at_home_pct",
    "total_econ_damage_bvnd",
    "struct_damage_bvnd",
    "movable_damage_bvnd",
    "movable_saved_bvnd",
    "model_sha256_lf",
    "content_prep_rate_per_min",
    "enable_local_packing",
    "local_pack_max_hh_size",
    # Phase 4 batch metadata, input integrity, internal report counters, and summary metrics
    "experiment_group",
    "status",
    "completed_at_utc",
    "inputs_sha256",
    "gama_heap_mem",
    "workers_used",
    "reports_emitted_obs",
    "reports_suppressed_obs",
    "reports_received",
    "reports_after_window",
    "reports_dedup_merged",
    "reports_merged_into_non_crowd",
    "counters_source",
    "stranded_danger_people_end",
    "services_created",
    "services_completed",
    "pending_unreached_missions",
    "false_alarm_trips",
    "misclassified_handled",
    "avg_response_min",
]
CROWD_DEDUP_RADIUS_M: float = 60.0  # meters; online Matchmaker sliding dedup radius (same target_id)
CROWD_DEDUP_WINDOW_MIN: int = 15  # minutes; online Matchmaker sliding dedup window
FIELD_BROADCAST_RADIUS_M: float = 120.0  # meters; local close_road / inform_alert propagation
FALSE_ALARM_VERIFY_MIN: float = 6.0  # minutes on-site verification for false alarm trips
MISCLASSIFIED_TIME_MULTIPLIER: float = 1.5  # only when the team actually switches services on site

# ML training & evaluation paths / hyperparameters (Phase 2, Plan Section 5.2.1)
CV_FOLDS: int = 5
CLASSICAL_MODEL_NAMES: tuple[str, ...] = (
    "logreg",
    "linear_svc",
    "random_forest",
    "xgboost",
)
ALL_MODEL_NAMES: tuple[str, ...] = CLASSICAL_MODEL_NAMES + ("xlm_roberta",)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logreg": "TF-IDF + Logistic Regression",
    "linear_svc": "TF-IDF + LinearSVC (Calibrated)",
    "random_forest": "TF-IDF + Random Forest",
    "xgboost": "TF-IDF + XGBoost",
    "xlm_roberta": "XLM-RoBERTa-base (Fine-tuned)",
}
TFIDF_PARAMS: dict[str, Any] = {
    "ngram_range": (1, 2),
    "max_features": 30000,
    "sublinear_tf": True,
    "min_df": 2,
}
XLMR_MODEL_NAME: str = "xlm-roberta-base"
XLMR_TRAIN_CONFIG: dict[str, Any] = {
    "max_length": 128,
    "batch_size": 32,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "epochs": 4,
    "bf16": True,
}
CV_RESULTS_PATH: Path = ML_RESULTS_DIR / "cv_results.csv"
VAL_COMPARISON_PATH: Path = ML_RESULTS_DIR / "val_comparison.csv"
TEST_COMPARISON_PATH: Path = ML_RESULTS_DIR / "test_comparison.csv"
BEST_MODEL_META_PATH: Path = ML_RESULTS_DIR / "best_model.json"
TRIAGE_METRICS_PATH: Path = ML_RESULTS_DIR / "triage_metrics.csv"
VN_ZEROSHOT_RESULTS_PATH: Path = ML_RESULTS_DIR / "vn_zeroshot_results.csv"
VN_ZEROSHOT_PREDS_PATH: Path = ML_RESULTS_DIR / "vn_zeroshot_predictions.csv"
ML_FIGURE_PATHS: dict[str, Path] = {
    "ml_01": FIGURES_DIR / "ml_01_dataset_class_distribution.png",
    "ml_02": FIGURES_DIR / "ml_02_model_comparison_val_test.png",
    "ml_03": FIGURES_DIR / "ml_03_confusion_matrix_best.png",
    "ml_04": FIGURES_DIR / "ml_04_confidence_and_triage_calibration.png",
    "ml_05": FIGURES_DIR / "ml_05_vn_hue_zeroshot_analysis.png",
}

# Physical incident thresholds & non-residential building exclusion (Phase 2, Plan Section 5.2.2)
# All thresholds are documented modeling assumptions shared between incident generation & GAMA.
NON_RESIDENTIAL_AMENITIES: tuple[str, ...] = (
    "bank",
    "bus_station",
    "cafe",
    "college",
    "community_centre",
    "doctors",
    "fire_station",
    "hospital",
    "library",
    "marketplace",
    "monastery",
    "motorcycle_parking",
    "parking",
    "place_of_worship",
    "police",
    "post_office",
    "research_institute",
    "restaurant",
    "school",
    "shelter",
    "theatre",
    "townhall",
    "university",
)
INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M: float = 0.50       # Normal HH, no usable upper refuge, road open
INCIDENT_HELP_SHELTER_NO_REFUGE_CUT_DEPTH_M: float = 0.30        # Normal HH, no usable upper refuge, road cut
INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M: float = 0.30  # Vulnerable HH, no usable upper refuge, road open
INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_CUT_DEPTH_M: float = 0.15   # Vulnerable HH, no usable upper refuge, road cut
INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M: float = 1.00            # Normal HH, upper refuge above water, road cut
INCIDENT_HELP_SHELTER_VULN_UPPER_OPEN_DEPTH_M: float = 0.50      # Vulnerable HH, upper refuge above water, road open
INCIDENT_HELP_SHELTER_VULN_UPPER_CUT_DEPTH_M: float = 0.30       # Vulnerable HH, upper refuge above water, road cut
# Legacy aliases retained for backward compatibility
INCIDENT_HELP_SHELTER_DEPTH_M: float = INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M
INCIDENT_HELP_SHELTER_VULN_DEPTH_M: float = INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M
INCIDENT_HELP_SHELTER_UPPER_ISOLATED_DEPTH_M: float = INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M
INCIDENT_DELIVER_SUPPLY_DEPTH_M: float = 0.15  # m matches CONTENT_PREP_MAX_DEPTH_M
VULNERABLE_NEIGHBOR_REPORT_RADIUS_M: float = 100.0  # m max distance for neighbor reporting on vulnerable HH
HOTSPOT_DUPLICATE_SHARE: float = 0.25  # Target share of actionable reports that form multi-report hotspots
CRITICAL_ROAD_REPORT_WEIGHT: float = 8.0  # weighted sampling, no guaranteed reports
DUPLICATE_REPORT_GAP_MIN_RANGE: tuple[int, int] = (2, 14)  # min gap so duplicates exercise 15-min online dedup

# Upper-floor refuge assignment when OSM building:levels is missing (modeling assumption, fixed per pair)
UPPER_REFUGE_PROB_BY_SUBZONE: dict[str, float] = {
    "con_hen": 0.35,
    "dong_ba_gia_hoi": 0.55,
    "phu_hoi_vy_da": 0.60,
    "citadel_high": 0.55,
}
UPPER_REFUGE_FLOOR_HEIGHT_M: float = 3.20  # meters above ground floor when has_upper_refuge=True

# JRC 2017 (Huizinga, de Moel & Szewczyk, EUR 28552 EN, DOI 10.2760/16510)
# Table 3-2: Asia Residential normalized depth-damage curve f(d)
JRC_ASIA_RESIDENTIAL_DEPTHS_M: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0,
)
JRC_ASIA_RESIDENTIAL_FACTORS: tuple[float, ...] = (
    0.00, 0.33, 0.49, 0.62, 0.72, 0.87, 0.93, 0.98, 1.00,
)
# Table 3-26: Residential content maximum damage relative to structure maximum damage
JRC_RESIDENTIAL_CONTENT_TO_STRUCT_RATIO: float = 0.50

# Parker, Tapsell & McCarthy (2007), Table 3 reference: movable fraction of residential contents
PARKER_MOVABLE_SHARE: float = 0.40  # 40% of total content value movable
CONTENT_PREP_RATE_PER_MIN: float = 0.008  # Trial assumption: 50 useful minutes to protect 40% unaided
LOCAL_PACK_MAX_HH_SIZE: int = 2  # Proxy for limited manpower. Vulnerable households also qualify.
CONTENT_PREP_MAX_DEPTH_M: float = 0.15  # Stop packing once indoor floor depth exceeds 0.15 m (modeling assumption)
# On-site volunteer/responder packing bonus: +0.5 pp/min (total 0.013/min) during direct joint packing only.
# Excludes verification time and misclassified switch surcharge; never changes PARKER_MOVABLE_SHARE (0.40).
VOLUNTEER_PREP_RATE_BONUS_PER_MIN: float = 0.005

# Economic valuation (Q4 2025 VND/m^2 on ground-floor asset_area_m2; Plan V2.1 Section 3.4 & Phase 3 confirmation)
# - Ministry of Construction Decision 425/QD-BXD (30/03/2026, Table 2, 2025 construction cost column):
#     Code 11120.02 (1-story masonry/RC roof): 5,710,000 VND/m^2
#     Code 11120.03 (2-3 story RC frame, no basement): 7,536,000 VND/m^2
#     Midpoint (avoids inferring floor-count mix from has_upper_refuge): 6,623,000 VND/m^2
# - Ministry of Construction Decision 409/QD-BXD (Table 101): Region 3 factor (Hue) = 1.028
# - JRC 2017 (Huizinga et al., EUR 28552 EN, DOI 10.2760/16510):
#     Depreciated factor = 0.60, undamageable fraction = 0.40 -> 0.36 * construction_cost
#     6,623,000 * 1.028 * 0.60 * (1 - 0.40) = 2,451,039.84 -> rounded 2,450,000 VND/m^2
#     Table 3-26: content max damage = 50% of rounded structure = 1,225,000 VND/m^2 (separate, no double counting)
ECONOMIC_PRICE_BASE_YEAR: str = "2025-Q4"
BXD_425_ONE_STORY_VND_PER_M2: float = 5_710_000.0
BXD_425_TWO_THREE_STORY_VND_PER_M2: float = 7_536_000.0
BXD_425_MIDPOINT_VND_PER_M2: float = 6_623_000.0
BXD_409_REGION3_FACTOR: float = 1.028
JRC_DEPRECIATED_FACTOR: float = 0.60
JRC_UNDAMAGEABLE_FRACTION: float = 0.40
JRC_STRUCT_MAX_VND_PER_M2: float = 2_450_000.0
JRC_CONTENT_MAX_VND_PER_M2: float = 1_225_000.0

# Phase 3 operational movement, patrol, boat, and task-handling parameters (identical across TH1, TH2, Oracle)
HOUSEHOLD_WALK_SPEED_DRY_MPS: float = 1.1             # m/s (~4.0 km/h), open road depth <= 0.15 m
HOUSEHOLD_WALK_SPEED_SHALLOW_MPS: float = 0.6         # m/s (~2.2 km/h), open road depth in (0.15, 0.35] m
HOUSEHOLD_VULNERABLE_SPEED_FACTOR: float = 0.7        # Applies to dry & shallow self-walking and escorted walking
ROAD_SHALLOW_SPEED_DEPTH_M: float = 0.15              # m; open-road flood depth triggering vehicle slowdown
VEHICLE_SHALLOW_SPEED_FACTOR: float = 0.5             # 50% speed reduction on open roads flooded > 0.15 m
CONTRIBUTOR_SPEED_MPS: float = 3.5                    # m/s (~12.6 km/h), open roads only
CONTRIBUTOR_PATROL_SPEED_MPS: float = 2.5             # m/s (~9.0 km/h) during patrolling
OFFICIAL_ROAD_SPEED_MPS: float = 5.0                  # m/s (~18.0 km/h), open roads
OFFICIAL_PATROL_SPEED_MPS: float = 3.5                # m/s (~12.6 km/h) during patrolling
OFFICIAL_BOAT_WATER_SPEED_MPS: float = 2.5            # m/s (~9.0 km/h) on navigable flooded roads & river corridors
BOAT_MIN_ROAD_FLOOD_DEPTH_M: float = 0.50             # m; surface roads require H >= pass_lvl + 0.15 m for boat transit
BOAT_CAPACITY_HOUSEHOLDS: int = 1                     # 1 full household per trip (families stay together)
PATROL_PERCEPTION_RADIUS_M: float = 100.0             # m along actually traversed road segments (no blind gaps)
PATROL_VISIBLE_FLOOD_DEPTH_M: float = 0.15            # m; local visible inundation cue (never reads global road_disconn)
# Official bulletin per-channel reach probability per issue (modeling assumption, deterministic CRN across TH1/TH2/Oracle)
BULLETIN_REACH_PROB_BY_CHANNEL: dict[str, float] = {
    "kttv_hue_s": 0.35,         # Weather/app push forecast (reaches ~35% of target subzone per bulletin)
    "pctt_official": 0.35,      # Provincial/city flood command bulletin
    "hue_s_loudspeaker": 0.45,  # Hue-S + ward loudspeaker broadcast
    "local_authority": 0.40,    # Local ward notice
    "market_management": 0.45,  # Market management notice to local zone
}

# On-site task handling durations (minutes; multiples of 6 min -> exact multiples of 3-min step even at 1.5x switch)
TASK_DURATION_MIN: dict[str, float] = {
    "help_shelter": 12.0,           # 4 steps (6 steps = 18 min when switched)
    "deliver_supply": 12.0,         # 4 steps (6 steps = 18 min when switched)
    "deliver_supply_urgent": 18.0,  # 6 steps (9 steps = 27 min when switched); Official-only tier 3 medical
    "close_road": 6.0,              # 2 steps (3 steps = 9 min when switched)
    "inform_alert": 6.0,            # 2 steps (3 steps = 9 min when switched)
}

# Standard Phase 3 simulation log schemas (Plan V2.1 Section 3.5)
TIMESERIES_COLUMNS: list[str] = [
    "cycle",
    "minute",
    "water_level_m",
    "flooded_bld_pct",
    "awareness_pct",
    "sheltered_pct",
    "safe_at_home_pct",
    "safe_pct",
    "pending_pct",
    "stranded_danger_people",
    "stranded_danger_pct",
    "danger_person_minutes",
    "vulnerable_rescued_pct",
    "services_created",
    "services_completed",
    "avg_response_min",
    "false_alarm_trips",
    "misclassified_handled",
    "struct_damage_bvnd",
    "movable_damage_bvnd",
    "movable_saved_bvnd",
    "total_econ_damage_bvnd",
]

MISSIONS_COLUMNS: list[str] = [
    "mission_id",
    "report_ids",
    "target_id",
    "target_type",
    "subzone",
    "source",
    "requested_service",
    "triage_tier",
    "confidence",
    "assigned_team_id",
    "assigned_team_type",
    "created_min",
    "received_min",
    "dispatched_min",
    "arrived_min",
    "completed_min",
    "status",
    "site_action",
    "served_service",
    "served_incident_id",
    "dedup_count",
    "first_arrival_team_id",
    "first_arrival_site",
    "last_arrived_min",
    "first_road_end",
    "last_observed_min",
    "confirmed_by",
]

ZONE_SUMMARY_COLUMNS: list[str] = [
    "subzone",
    "households",
    "people",
    "sheltered_people",
    "safe_at_home_people",
    "pending_people",
    "stranded_danger_people",
    "danger_person_minutes",
    "incidents_help_shelter",
    "incidents_deliver_supply",
    "incidents_close_road",
    "incidents_inform_alert",
    "detected_incidents",
    "reached_incidents",
    "completed_incidents",
    "vulnerable_hh_total",
    "vulnerable_hh_needed",
    "vulnerable_hh_detected",
    "vulnerable_hh_reached",
    "vulnerable_hh_rescued",
    "critical_roads_cut",
    "critical_roads_detected",
    "critical_roads_reached",
    "struct_damage_bvnd",
    "movable_damage_bvnd",
    "movable_saved_bvnd",
    "total_econ_damage_bvnd",
    "initial_struct_damage_bvnd",
    "initial_movable_damage_bvnd",
    "window_struct_damage_bvnd",
    "window_movable_damage_bvnd",
]

# One row per potential incident. Execution timestamps are nullable, including
# activation (the household may already have reached a safe location).
INCIDENT_LOG_COLUMNS: list[str] = [
    "incident_id", "target_id", "subzone", "service_type", "true_priority",
    "onset_minute", "activated_min", "detected_min", "detection_source",
    "reached_min", "resolved_min", "assisted_packing_min",
]

HOUSEHOLD_LOG_COLUMNS: list[str] = [
    "household_id", "household_size", "subzone", "initial_status", "initial_upper",
    "first_aware_min", "first_warned_min", "packing_min", "assisted_packing_min",
    "saved_content_ratio", "final_status", "danger_person_minutes", "recovered_routes",
    "final_upper", "away_from_home",
    "reacted_min", "first_packing_min", "local_help_source", "local_alert_mission", "local_team_id",
    "local_dispatch_min", "local_arrival_min", "local_end_min", "local_assisted_min",
]

# Event stream & bulletin column contracts
OFFICIAL_BULLETIN_COLUMNS: list[str] = [
    "bulletin_id",
    "observed_at",
    "issued_at",
    "valid_at",
    "issued_min",
    "subzone",
    "channel",
    "message",
    "source_url",
    "time_note",
]

REPORT_LINK_COLUMNS: list[str] = ["report_id", "incident_id"]  # environment only

CROWD_EVENT_COLUMNS: list[str] = [
    "report_id",
    "observed_minute",
    "received_minute",
    "service_type",
    "triage_tier",
    "confidence",
    "target_id",
    "target_x",
    "target_y",
    "subzone",
]

HOUSEHOLD_COLUMNS: list[str] = [
    "household_id",
    "household_size",
    "footprint_id",
    "bld_id",
    "subzone",
    "home_x",
    "home_y",
    "home_area_m2",
    "asset_area_m2",
    "hh_in_footprint",
    "home_elev_m",
    "home_wet_lvl",
    "dem_row",
    "dem_col",
    "home_road_id",
    "has_upper_refuge",
    "refuge_floor_elev_m",
    "vulnerable",
    "non_reacting",
    "reaction_delay_min",
    "evac_depth_trigger_m",
]

INCIDENT_COLUMNS: list[str] = [
    "incident_id",
    "target_id",
    "target_type",
    "subzone",
    "target_x",
    "target_y",
    "onset_minute",
    "end_minute",
    "pre_existing",
    "service_type",
    "true_priority",
    "peak_depth_m",
    "vulnerable_target",
    "is_critical_road",
]

EVENT_AUDIT_COLUMNS: list[str] = [
    "report_id",
    "source_msg_id",
    "incident_id",
    "target_id",
    "target_type",
    "subzone",
    "target_x",
    "target_y",
    "is_duplicate",
    "report_source",
    "pre_existing",
    "onset_minute",
    "reportable_minute",
    "observed_minute",
    "received_minute",
    "in_window",
    "true_label",
    "true_priority",
    "pred_label",
    "pred_priority",
    "confidence",
    "in_ml_stream",
    "in_oracle_stream",
    "outcome_ml",
    "filter_reason_ml",
    "filter_reason_oracle",
]

_MEDICAL_KEYWORD_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in MEDICAL_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


def has_medical_emergency_keyword(text: str) -> bool:
    """Return True if text matches any locked English medical emergency keyword."""
    if not isinstance(text, str) or not text:
        return False
    return bool(_MEDICAL_KEYWORD_PATTERN.search(text))


def compute_ml_triage_priority(pred_label: str, text_raw: str) -> int:
    """Locked TH2 triage priority from predicted label + locked medical keywords."""
    base = LABEL_BASE_PRIORITY[pred_label]
    if pred_label == "deliver_supply" and has_medical_emergency_keyword(text_raw):
        return 3
    return base


def scenario_name(
    flood: str,
    seed: int,
    offset_m: float = 0.0,
    delay_profile: str = "base",
) -> str:
    """Canonical scenario ID encoding flood, seed, datum offset, and delay profile."""
    if flood not in FLOOD_SCENARIOS:
        raise ValueError(f"Unsupported flood scenario: {flood}")
    if delay_profile not in CROWD_DELAY_PROFILES_MIN:
        raise ValueError(f"Unsupported delay profile: {delay_profile}")
    cm = int(round(offset_m * 100))
    sign = "m" if cm < 0 else "p"
    return f"{flood}_s{int(seed)}_off{sign}{abs(cm):02d}_{delay_profile}"


def phase4_run_id(
    flood: str,
    seed: int,
    sim_mode: str,
    offset_m: float = 0.0,
    delay_profile: str = "base",
    nb_contributors: int = NB_CONTRIBUTORS,
    p_accept_service: float = P_ACCEPT_SERVICE,
    enable_crowd_channel: bool = True,
) -> str:
    """Canonical Phase 4 run_id uniquely encoding scenario, mode, crowd flag, contributors, and p_accept."""
    if sim_mode not in SIM_MODES:
        raise ValueError(f"Unsupported sim_mode: {sim_mode}")
    scen = scenario_name(flood, seed, offset_m, delay_profile)
    nocrowd = "_nocrowd" if (sim_mode != "case1_official_only" and not enable_crowd_channel) else ""
    p_pct = int(round(float(p_accept_service) * 100))
    return f"{scen}_{sim_mode}{nocrowd}_c{int(nb_contributors):03d}_p{p_pct:03d}"


def ensure_directories() -> None:
    """Create all standard project directories if they do not exist."""
    for directory in (
        ARCHIVE_HANOI_GIS_DIR,
        RAW_DATA_DIR,
        GIS_CACHE_DIR,
        PROCESSED_DATA_DIR,
        GAMA_INPUTS_DIR,
        GAMA_INCLUDES_DIR,
        GAMA_MODELS_DIR,
        CLASSICAL_MODELS_DIR,
        ML_RESULTS_DIR,
        EVENT_AUDIT_DIR,
        SIM_LOGS_DIR,
        SIM_LOGS_PHASE4_DIR,
        PHASE4_RESULTS_DIR,
        FIGURES_DIR,
        APP_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
