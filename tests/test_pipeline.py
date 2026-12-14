"""Automated verification tests for the flood crowdsourcing DATN pipeline.

Phase 1 coverage:
  - Raw Figure Eight / Appen CSV integrity
  - Vietnamese zero-shot auxiliary test set (50 rows, 10/class)
  - Cleaned dataset, 5-class priority rules, and strict zero-leakage splits
  - Standardized EPSG:32648 Hanoi GIS shapefiles, single-component road graph,
    3 critical roads, 5 elevated rescue centers, watertight dyke DEM (>= 13.5 m)
  - Moderate & extreme hydrograph CSV curves synced to gama_project/includes/
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.ops import unary_union

from src.config import (
    CLEAN_DATASET_PATH,
    CRS_UTM,
    DYKE_MIN_ELEV_M,
    FLOOD_CURVE_EXTREME_PATH,
    FLOOD_CURVE_MODERATE_PATH,
    FLOOD_CURVE_SPECS,
    FLOOD_PEAK_MINUTE,
    GAMA_INCLUDES_DIR,
    GIS_BUILDINGS_PATH,
    GIS_DEM_PATH,
    GIS_DEM_PRJ_PATH,
    GIS_DYKE_PATH,
    GIS_METADATA_PATH,
    GIS_RESCUE_CENTERS_PATH,
    GIS_RIVER_PATH,
    GIS_ROADS_PATH,
    LABEL_NAMES,
    LABEL_TO_ID,
    MIN_BUILDING_AREA_M2,
    NUM_CRITICAL_ROADS,
    NUM_RESCUE_CENTERS,
    PREPROCESS_STATS_PATH,
    RAW_CATEGORIES_PATH,
    RAW_MESSAGES_PATH,
    RIVER_MAX_ELEV_M,
    SIM_TOTAL_MINUTES,
    TEST_PATH,
    TEST_RATIO,
    TRAIN_PATH,
    TRAIN_RATIO,
    VAL_PATH,
    VAL_RATIO,
    VN_ZEROSHOT_PATH,
    VN_ZEROSHOT_PER_CLASS,
    VN_ZEROSHOT_TOTAL,
)


def _read_esri_ascii(path: Path) -> tuple[dict[str, float], np.ndarray]:
    lines = path.read_text(encoding="ascii").strip().splitlines()
    header: dict[str, float] = {}
    for line in lines[:6]:
        key, val = line.split()
        header[key.lower()] = float(val)
    grid = np.loadtxt(lines[6:], dtype=np.float64)
    assert grid.shape == (int(header["nrows"]), int(header["ncols"]))
    return header, grid


# ------------------------------------------------------------------------------
# 1. Text datasets & anti-leakage verification
# ------------------------------------------------------------------------------


def test_raw_figure_eight_csvs_present_and_valid() -> None:
    msg = pd.read_csv(RAW_MESSAGES_PATH, low_memory=False)
    cat = pd.read_csv(RAW_CATEGORIES_PATH, low_memory=False)
    assert {"id", "message", "original", "genre"}.issubset(msg.columns)
    assert {"id", "categories"}.issubset(cat.columns)
    assert len(msg) >= 26_000
    assert len(cat) >= 26_000


def test_vn_yagi_zeroshot_50_balanced() -> None:
    df = pd.read_csv(VN_ZEROSHOT_PATH, encoding="utf-8")
    assert list(df.columns) == ["id", "text_raw", "true_label", "true_priority", "note"]
    assert len(df) == VN_ZEROSHOT_TOTAL == 50
    assert not df.isna().any().any()
    assert df["text_raw"].nunique() == 50
    counts = df["true_label"].value_counts().to_dict()
    for label in LABEL_NAMES:
        assert counts.get(label) == VN_ZEROSHOT_PER_CLASS
    assert set(df.loc[df["true_label"] == "help_shelter", "true_priority"]) == {3}
    assert set(df.loc[df["true_label"] == "deliver_supply", "true_priority"]).issubset({2, 3})
    assert set(df.loc[df["true_label"] == "close_road", "true_priority"]) == {2}
    assert set(df.loc[df["true_label"] == "inform_alert", "true_priority"]) == {1}
    assert set(df.loc[df["true_label"] == "irrelevant", "true_priority"]) == {0}


def test_clean_dataset_and_zero_leakage_splits() -> None:
    clean = pd.read_csv(CLEAN_DATASET_PATH)
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    test = pd.read_csv(TEST_PATH)

    expected_cols = [
        "id",
        "genre",
        "text_raw",
        "text_clean",
        "label",
        "label_id",
        "priority",
        "medical_help",
    ]
    for frame in (clean, train, val, test):
        assert list(frame.columns) == expected_cols
        assert not frame.isna().any().any()
        assert set(frame["label"]).issubset(set(LABEL_NAMES))

    assert len(train) + len(val) + len(test) == len(clean)
    assert math.isclose(len(train) / len(clean), TRAIN_RATIO, abs_tol=0.002)
    assert math.isclose(len(val) / len(clean), VAL_RATIO, abs_tol=0.002)
    assert math.isclose(len(test) / len(clean), TEST_RATIO, abs_tol=0.002)

    # Zero leakage: pairwise disjoint text_clean sets
    s_train = set(train["text_clean"])
    s_val = set(val["text_clean"])
    s_test = set(test["text_clean"])
    assert len(s_train) == len(train)
    assert len(s_val) == len(val)
    assert len(s_test) == len(test)
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_test)
    assert s_val.isdisjoint(s_test)

    # Label-ID and priority mapping contracts
    assert (clean["label"].map(LABEL_TO_ID) == clean["label_id"]).all()
    med_supply = clean[(clean["label"] == "deliver_supply") & (clean["medical_help"] == 1)]
    non_med_supply = clean[(clean["label"] == "deliver_supply") & (clean["medical_help"] == 0)]
    assert (med_supply["priority"] == 3).all()
    assert (non_med_supply["priority"] == 2).all()
    assert (clean.loc[clean["label"] == "help_shelter", "priority"] == 3).all()
    assert (clean.loc[clean["label"] == "close_road", "priority"] == 2).all()
    assert (clean.loc[clean["label"] == "inform_alert", "priority"] == 1).all()
    assert (clean.loc[clean["label"] == "irrelevant", "priority"] == 0).all()

    # Preprocessing log sanity (related == 2 removed)
    stats = json.loads(PREPROCESS_STATS_PATH.read_text(encoding="utf-8"))
    assert stats["related_eq_2_dropped"] > 0
    assert stats["clean_dataset_rows"] == len(clean)


# ------------------------------------------------------------------------------
# 2. Hanoi GIS integrity & DEM barrier checks
# ------------------------------------------------------------------------------


def test_shapefiles_crs_and_non_empty() -> None:
    expected_crs = CRS.from_string(CRS_UTM)
    for shp in (
        GIS_RIVER_PATH,
        GIS_DYKE_PATH,
        GIS_ROADS_PATH,
        GIS_BUILDINGS_PATH,
        GIS_RESCUE_CENTERS_PATH,
    ):
        assert shp.exists(), f"Missing shapefile: {shp}"
        gdf = gpd.read_file(shp)
        assert len(gdf) > 0, f"Empty shapefile: {shp.name}"
        assert gdf.crs is not None and gdf.crs == expected_crs, f"Bad CRS in {shp.name}: {gdf.crs}"
        assert not gdf.geometry.isna().any(), f"Null geometry in {shp.name}"
        assert not gdf.geometry.is_empty.any(), f"Empty geometry in {shp.name}"


def test_roads_single_connected_component_and_three_critical() -> None:
    roads = gpd.read_file(GIS_ROADS_PATH)
    assert {"road_id", "highway", "zone", "is_crit"}.issubset(roads.columns)
    assert int((roads["is_crit"] == 1).sum()) == NUM_CRITICAL_ROADS
    assert (roads["zone"] == "outside_dyke").sum() > 20
    assert (roads["zone"] == "inside_dyke").sum() > 20

    graph = nx.Graph()
    for geom in roads.geometry:
        coords = list(geom.coords)
        u = (round(coords[0][0], 2), round(coords[0][1], 2))
        v = (round(coords[-1][0], 2), round(coords[-1][1], 2))
        assert u != v
        graph.add_edge(u, v)
    assert nx.number_connected_components(graph) == 1


def test_buildings_and_rescue_centers_attributes() -> None:
    buildings = gpd.read_file(GIS_BUILDINGS_PATH)
    assert {"bld_id", "zone", "elev_m", "is_safe"}.issubset(buildings.columns)
    assert set(buildings["zone"]) == {"outside_dyke", "inside_dyke"}
    assert (buildings.geometry.area >= MIN_BUILDING_AREA_M2 - 1e-3).all()
    assert (buildings.loc[buildings["zone"] == "inside_dyke", "is_safe"] == 1).all()
    assert (buildings.loc[buildings["zone"] == "outside_dyke", "is_safe"] == 0).all()
    assert len(buildings) <= 2500

    centers = gpd.read_file(GIS_RESCUE_CENTERS_PATH)
    assert len(centers) == NUM_RESCUE_CENTERS == 5
    assert {"rc_id", "name", "elev_m"}.issubset(centers.columns)
    assert (centers["elev_m"] >= DYKE_MIN_ELEV_M).all()


def test_dem_and_watertight_dyke_at_extreme_peak() -> None:
    assert GIS_DEM_PATH.exists() and GIS_DEM_PRJ_PATH.exists()
    header, dem = _read_esri_ascii(GIS_DEM_PATH)
    nrows, ncols = dem.shape
    cs = header["cellsize"]
    xmin = header["xllcorner"]
    ymax = header["yllcorner"] + nrows * cs
    transform = from_origin(xmin, ymax, cs, cs)

    assert not np.any(dem == header["nodata_value"])

    river = gpd.read_file(GIS_RIVER_PATH)
    dyke = gpd.read_file(GIS_DYKE_PATH)
    centers = gpd.read_file(GIS_RESCUE_CENTERS_PATH)

    river_mask = rasterize(
        [(unary_union(river.geometry), 1)], out_shape=dem.shape, transform=transform, dtype="uint8"
    ).astype(bool)
    dyke_mask = rasterize(
        [(unary_union(dyke.geometry), 1)],
        out_shape=dem.shape,
        transform=transform,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)

    assert dem[river_mask].max() <= RIVER_MAX_ELEV_M + 0.01
    assert dem[dyke_mask].min() >= DYKE_MIN_ELEV_M

    # 8-connected flood-fill from river at extreme peak (11.30 m) must NEVER reach any rescue center
    peak_extreme = FLOOD_CURVE_SPECS["extreme"]["peak_m"]
    visited = np.zeros_like(river_mask, dtype=bool)
    queue: deque[tuple[int, int]] = deque(zip(*np.where(river_mask)))
    visited[river_mask] = True
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < nrows and 0 <= nc < ncols and not visited[nr, nc]:
                    if dem[nr, nc] <= peak_extreme:
                        visited[nr, nc] = True
                        queue.append((nr, nc))

    buildings = gpd.read_file(GIS_BUILDINGS_PATH)
    for pt in list(centers.geometry) + list(buildings.loc[buildings["zone"] == "inside_dyke"].geometry.centroid):
        col_f, row_f = ~transform @ (pt.x, pt.y)
        r = int(np.clip(math.floor(row_f), 0, nrows - 1))
        c = int(np.clip(math.floor(col_f), 0, ncols - 1))
        assert not visited[r, c], "Extreme flood breached dyke into protected inside_dyke zone!"

    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["crs"] == CRS_UTM
    assert meta["dem_source"] in {"copernicus_glo30_dyke_burned", "synthetic_distance_fallback"}
    assert meta["counts"]["critical_roads"] == 3
    assert meta["counts"]["rescue_centers"] == 5


def test_flood_curves_and_gama_sync() -> None:
    for scenario, path in (
        ("moderate", FLOOD_CURVE_MODERATE_PATH),
        ("extreme", FLOOD_CURVE_EXTREME_PATH),
    ):
        assert path.exists()
        synced = GAMA_INCLUDES_DIR / path.name
        assert synced.exists()
        assert path.read_bytes() == synced.read_bytes()

        df = pd.read_csv(path)
        assert list(df.columns) == ["minute", "water_level_m"]
        assert len(df) == SIM_TOTAL_MINUTES + 1 == 226
        assert df["minute"].tolist() == list(range(SIM_TOTAL_MINUTES + 1))
        assert math.isclose(df.loc[0, "water_level_m"], FLOOD_CURVE_SPECS[scenario]["start_m"], abs_tol=1e-4)
        assert (df.loc[FLOOD_PEAK_MINUTE:, "water_level_m"] == FLOOD_CURVE_SPECS[scenario]["peak_m"]).all()
        assert (df["water_level_m"].diff().dropna() >= -1e-9).all()
