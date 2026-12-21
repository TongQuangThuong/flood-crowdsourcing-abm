"""Automated verification tests for the Hue flood crowdsourcing DATN pipeline (V2.1).

Phase 1 coverage (Plan V2.1, Section 6):
  - ML datasets: 25,891 clean rows, zero NaN, related==2 removed, 3 disjoint splits
    on text_clean, priority contracts; 50 unique Vietnamese Hue auxiliary sentences
    (10/class, 5-6 well-meaning comments in irrelevant).
  - GIS (Hue, EPSG:32648): full coverage of Con Hen north tip (~16.48868 N),
    Song Huong vs Con Hen island overlap < 1 m2, isolated water distinguished from
    river flood sources, zero building centroids in water, exact conservation of
    area_m2 and n_foot between buildings_footprints_hue.csv and 50 m clusters,
    Con Hen clusters > 80, DBF attribute names <= 10 chars, complete gis_metadata.json.
  - Roads & Terrain: dry main road network 1 connected component, retains Phu Luu
    and Dap Da, removing Phu Luu isolates Con Hen, exact 4 critical segments,
    pass_lvl scenario rules, FABDEM V1-2 25 m without nodata, river-only carving
    <= 0.50 m with untouched land cells, 5 DEM checkpoints + Chuong Duong 08h30
    comparison, 6 real OSM rescue centers across both banks (180-300 cap each).
  - Time & Bulletins: 901-row PCHIP curves for oct2025 & nov2023 matching in-window
    knots, nov2023 05h ≈ 3.87 m & 20h ≈ 4.22 m (<= 0.01 m), peak 4.34 m at min 720
    then receding; official_bulletins_<flood>.csv with pre-05h warnings; exact byte
    sync to gama_project/includes/.
  - Preview & Cleanup: preview.gaml updated for Hue, overview PNG generated,
    Hanoi archive preserved, and legacy Hanoi artifacts removed from active paths.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import joblib
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import shapely as sh
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin, rowcol
from scipy.ndimage import binary_propagation
from shapely.geometry import Point, box
from shapely.ops import unary_union

from src.config import (
    ALL_MODEL_NAMES,
    ARCHIVE_HANOI_GIS_DIR,
    BBOX_WGS84,
    BEST_MODEL_META_PATH,
    BUILDING_CLUSTER_ELEV_SPLIT_M,
    BUILDINGS_FOOTPRINTS_PATH,
    CANDIDATE_REPORTS_PER_SCENARIO,
    CLASSICAL_MODEL_NAMES,
    CLASSICAL_MODELS_DIR,
    CLEAN_DATASET_PATH,
    CON_HEN_MIN_CLUSTERS_WARN,
    CROWD_DELAY_PROFILES_MIN,
    CROWD_EVENT_COLUMNS,
    CRS_UTM,
    CRS_WGS84,
    CV_FOLDS,
    CV_RESULTS_PATH,
    DEM_CELLSIZE_M,
    DEM_RAW_BACKUP_PATH,
    EVENT_AUDIT_COLUMNS,
    EVENT_AUDIT_DIR,
    FIGURES_DIR,
    FLOOD_CURVE_PATHS,
    FLOOD_SCENARIOS,
    GAMA_INCLUDES_DIR,
    GAMA_INPUTS_DIR,
    GAMA_MODELS_DIR,
    GIS_BUILDINGS_PATH,
    GIS_DEM_PATH,
    GIS_DEM_PRJ_PATH,
    GIS_METADATA_PATH,
    GIS_OVERVIEW_FIGURE_PATH,
    GIS_RESCUE_CENTERS_PATH,
    GIS_RIVER_PATH,
    GIS_ROADS_PATH,
    HOUSEHOLD_COLUMNS,
    HOUSEHOLD_SIZE_COUNTS_1000,
    ID_TO_LABEL,
    INCIDENT_COLUMNS,
    INITIAL_URGENT_OBSERVATION_WINDOW_MIN,
    KIM_LONG_KNOTS,
    LABEL_NAMES,
    LABEL_TO_ID,
    MAX_ISLAND_RIVER_OVERLAP_M2,
    MIN_BUILDING_AREA_M2,
    ML_FIGURE_PATHS,
    ML_RESULTS_DIR,
    NB_HOUSEHOLDS,
    NB_SIMULATED_PEOPLE,
    NB_VULNERABLE_HOUSEHOLDS,
    NON_RESIDENTIAL_AMENITIES,
    NUM_CRITICAL_ROADS,
    NUM_RESCUE_CENTERS,
    OFFICIAL_BULLETIN_COLUMNS,
    OFFICIAL_BULLETINS_PATHS,
    PREPROCESS_STATS_PATH,
    PROJECT_ROOT,
    RAW_CATEGORIES_PATH,
    RAW_DATA_DIR,
    RAW_MESSAGES_PATH,
    REPORT_LINK_COLUMNS,
    RESCUE_CENTER_CAPACITY_MAX,
    RESCUE_CENTER_CAPACITY_MIN,
    RIVER_CARVE_MAX_ELEV_M,
    ROAD_PASS_LEVEL_RULES_M,
    SENSITIVITY_SEEDS,
    SERVICE_LABELS,
    SIM_SEEDS,
    SIM_START_HOUR_VN,
    SIM_TOTAL_MINUTES,
    SUBZONES,
    TEST_COMPARISON_PATH,
    TEST_PATH,
    TEST_PREDICTIONS_BEST_PATH,
    TEST_RATIO,
    TFIDF_PARAMS,
    TRAIN_PATH,
    TRAIN_RATIO,
    TRANSFORMER_MODEL_DIR,
    TRIAGE_METRICS_PATH,
    VAL_COMPARISON_PATH,
    VAL_PATH,
    VAL_RATIO,
    VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT,
    VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT,
    VN_ZEROSHOT_PATH,
    VN_ZEROSHOT_PER_CLASS,
    VN_ZEROSHOT_PREDS_PATH,
    VN_ZEROSHOT_RESULTS_PATH,
    VULNERABLE_NEIGHBOR_REPORT_RADIUS_M,
    VN_ZEROSHOT_TOTAL,
    compute_ml_triage_priority,
    scenario_name,
)
from src.model_validation import (
    checkpoint_checksums,
    select_best_model,
    triage_metrics,
    verify_predictions,
)
from src.generate_gama_events import (
    build_candidate_report_plan,
    compute_road_shelter_disconnect_stages,
    default_phase4_scenario_specs,
    generate_households,
    generate_incidents,
    load_hue_gis_context,
    materialize_event_streams,
    simulate_online_matchmaker_dedup,
)
from src.prepare_gis_hue import (
    connected_flood_levels,
    road_is_cut,
    road_wet_levels,
    split_by_elevation,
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
# 1. Text datasets & anti-leakage verification (ML Phase 1)
# ------------------------------------------------------------------------------


def test_raw_figure_eight_csvs_present_and_valid() -> None:
    msg = pd.read_csv(RAW_MESSAGES_PATH, low_memory=False)
    cat = pd.read_csv(RAW_CATEGORIES_PATH, low_memory=False)
    assert {"id", "message", "original", "genre"}.issubset(msg.columns)
    assert {"id", "categories"}.issubset(cat.columns)
    assert len(msg) == 26_248
    assert len(cat) == 26_248


def test_vn_hue_zeroshot_50_balanced_and_realistic() -> None:
    assert VN_ZEROSHOT_PATH.name == "vn_hue_zeroshot_50.csv"
    df = pd.read_csv(VN_ZEROSHOT_PATH, encoding="utf-8")
    assert list(df.columns) == ["id", "text_raw", "true_label", "true_priority", "note"]
    assert len(df) == VN_ZEROSHOT_TOTAL == 50
    assert not df.isna().any().any()
    assert df["text_raw"].nunique() == 50

    counts = df["true_label"].value_counts().to_dict()
    for label in LABEL_NAMES:
        assert counts.get(label) == VN_ZEROSHOT_PER_CLASS == 10

    assert set(df.loc[df["true_label"] == "help_shelter", "true_priority"]) == {3}
    assert set(df.loc[df["true_label"] == "deliver_supply", "true_priority"]).issubset({2, 3})
    assert (df.loc[df["true_label"] == "deliver_supply", "true_priority"] == 3).sum() >= 2
    assert set(df.loc[df["true_label"] == "close_road", "true_priority"]) == {2}
    assert set(df.loc[df["true_label"] == "inform_alert", "true_priority"]) == {1}
    assert set(df.loc[df["true_label"] == "irrelevant", "true_priority"]) == {0}

    # Verify 5-6 well-meaning non-actionable comments (boosting/prayers/empathy) in irrelevant
    irr = df[df["true_label"] == "irrelevant"]
    well_meaning = irr["note"].str.contains("thiện chí", case=False, na=False).sum()
    assert (
        VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT
        <= int(well_meaning)
        <= VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT
    )

    # Confirm Hue geographic context (no Hanoi Red River dyke contamination)
    joined_text = " ".join(df["text_raw"].tolist()).lower()
    for landmark in ("cồn hến", "đập đá", "chợ đông ba", "chương dương", "nguyễn công trứ", "phú lưu"):
        assert landmark in joined_text, f"Missing Hue landmark '{landmark}' in vn_hue_zeroshot_50.csv"
    assert "phúc xá" not in joined_text and "hồng hà" not in joined_text
    # Ensure post-01/07/2025 Hue administrative ward naming (no outdated ward/province names)
    for outdated in ("phường phú hội", "phường gia hội", "phường đông ba", "tỉnh thừa thiên huế", "quận thuận hóa"):
        assert outdated not in joined_text, f"Outdated pre-merger name '{outdated}' in vn_hue_zeroshot_50.csv"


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

    assert len(clean) == 25_891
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
    assert stats["clean_dataset_rows"] == len(clean) == 25_891


# ------------------------------------------------------------------------------
# 2. Hue GIS integrity, water QC, buildings conservation, and metadata
# ------------------------------------------------------------------------------


def test_hue_shapefiles_crs_dbf_and_extent() -> None:
    expected_crs = CRS.from_string(CRS_UTM)
    for shp in (
        GIS_RIVER_PATH,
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
        for col in gdf.columns:
            if col != "geometry":
                assert len(col) <= 10, f"DBF column '{col}' in {shp.name} exceeds 10 chars"

    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["crs"] == CRS_UTM
    assert meta["bbox_wgs84"] == BBOX_WGS84
    assert meta["water_qc"]["con_hen_inside_bbox"] is True
    assert meta["water_qc"]["con_hen_north_lat_deg"] <= BBOX_WGS84["lat_max"]
    assert meta["water_qc"]["song_huong_con_hen_overlap_m2"] < MAX_ISLAND_RIVER_OVERLAP_M2

    # Check water layer separates connected flood sources (is_source=1) vs isolated water (is_source=0)
    river = gpd.read_file(GIS_RIVER_PATH)
    assert {"riv_id", "name", "water_type", "is_source", "area_m2"}.issubset(river.columns)
    assert int((river["is_source"] == 1).sum()) == 3
    assert int((river["is_source"] == 0).sum()) >= 1

    # Verify licenses & attribution in metadata
    lic = meta["licenses_and_attribution"]
    assert "ODbL" in lic["osm"]
    assert "CDLA-Permissive-2.0" in lic["microsoft_buildings"]
    assert "FABDEM" in lic["fabdem"]


def test_buildings_conservation_and_no_water_centroids() -> None:
    buildings = gpd.read_file(GIS_BUILDINGS_PATH)
    river = gpd.read_file(GIS_RIVER_PATH)
    fp_df = pd.read_csv(BUILDINGS_FOOTPRINTS_PATH)

    assert {"bld_id", "subzone", "area_m2", "n_foot", "elev_m", "levels"}.issubset(buildings.columns)
    assert list(fp_df.columns) == [
        "footprint_id",
        "bld_id",
        "subzone",
        "x",
        "y",
        "area_m2",
        "elev_m",
        "levels",
        "osm_amenity",
    ]
    assert set(buildings["subzone"]) == set(SUBZONES)
    assert set(fp_df["subzone"]) == set(SUBZONES)

    # Exact area and footprint-count conservation between filtered footprints and 50 m clusters
    assert int(buildings["n_foot"].sum()) == len(fp_df)
    assert math.isclose(
        float(buildings["area_m2"].sum()),
        float(fp_df["area_m2"].sum()),
        rel_tol=0.0,
        abs_tol=0.5,
    )
    assert (fp_df["area_m2"] >= MIN_BUILDING_AREA_M2 - 1e-3).all()
    assert set(fp_df["bld_id"]) == set(buildings["bld_id"])
    assert fp_df.footprint_id.is_unique and buildings.bld_id.is_unique
    elevation = fp_df.groupby("bld_id").elev_m
    assert (elevation.max() - elevation.min()).round(3).max() <= BUILDING_CLUSTER_ELEV_SPLIT_M

    # Households use original coordinates. The preview uses the representative polygon.
    header, raw = _read_esri_ascii(DEM_RAW_BACKUP_PATH)
    size = header["cellsize"]
    transform = from_origin(header["xllcorner"], header["yllcorner"] + len(raw) * size, size, size)
    rows, cols = rowcol(transform, fp_df.x, fp_df.y)
    assert np.array_equal(raw[rows, cols], fp_df.elev_m)
    rows, cols = rowcol(transform, buildings.centroid.x, buildings.centroid.y)
    assert np.array_equal(rows, buildings.dem_row)
    assert np.array_equal(cols, buildings.dem_col)

    # Every cluster sum matches its linked footprints in buildings_footprints_hue.csv
    grp_area = fp_df.groupby("bld_id")["area_m2"].sum()
    grp_cnt = fp_df.groupby("bld_id")["footprint_id"].count()
    bld_indexed = buildings.set_index("bld_id")
    assert (bld_indexed["n_foot"] == grp_cnt.reindex(bld_indexed.index)).all()
    assert np.allclose(bld_indexed["area_m2"].to_numpy(), grp_area.reindex(bld_indexed.index).to_numpy(), atol=0.05)

    # Zero building centroids inside river/water polygons
    water_union = unary_union(river.geometry)
    assert not buildings.geometry.centroid.within(water_union).any()
    fp_pts = gpd.GeoSeries([Point(x, y) for x, y in zip(fp_df["x"], fp_df["y"])], crs=CRS_UTM)
    assert not fp_pts.within(water_union).any()

    # Expected range from the study-area estimate, including the northern tip.
    assert 2500 <= len(buildings) <= 3400
    con_hen_clusters = int((buildings["subzone"] == "con_hen").sum())
    assert con_hen_clusters > CON_HEN_MIN_CLUSTERS_WARN


def test_elevation_bands_handle_ties_and_exact_boundary() -> None:
    assert split_by_elevation([4.559, 1.496, 4.559, 4.559], 1.20) == [[1], [0, 2, 3]]
    assert split_by_elevation([3.401, 1.0, 2.2, 2.201, 3.402], 1.20) == [[1, 2], [3, 0], [4]]


# ------------------------------------------------------------------------------
# 3. Roads, Phu Luu cut-edge, 4 critical segments, DEM, and 6 rescue centers
# ------------------------------------------------------------------------------


def test_roads_connectivity_phu_luu_dap_da_and_four_critical() -> None:
    roads = gpd.read_file(GIS_ROADS_PATH)
    expected_cols = {"road_id", "name", "highway", "subzone", "length_m", "is_bridge", "pass_lvl", "wet_lvl", "is_crit"}
    assert expected_cols.issubset(roads.columns)
    assert set(roads["subzone"]) == set(SUBZONES)
    assert int((roads["is_crit"] == 1).sum()) == NUM_CRITICAL_ROADS == 4

    # Check Dap Da & Phu Luu presence and pass_lvl scenario parameters
    crit = roads[roads["is_crit"] == 1]
    crit_names = " | ".join(crit["name"].fillna("").tolist()).lower()
    for expected_name in ("đập đá", "phú lưu", "chương dương", "nguyễn công trứ"):
        assert expected_name in crit_names, f"Missing critical road '{expected_name}' in {crit_names}"

    dap_da = roads[(roads["name"].fillna("").str.lower() == "đập đá") & (roads["is_bridge"] == 1)]
    phu_luu = roads[(roads["name"].fillna("").str.lower() == "cầu phú lưu") & (roads["is_bridge"] == 1)]
    assert len(dap_da) == 1 and (dap_da["pass_lvl"] == ROAD_PASS_LEVEL_RULES_M["dap_da"]).all()
    assert len(phu_luu) == 1 and (phu_luu["pass_lvl"] == ROAD_PASS_LEVEL_RULES_M["phu_luu"]).all()
    assert (dap_da["is_crit"] == 1).all() and (phu_luu["is_crit"] == 1).all()

    # Major high bridge spans (separated from ground approaches) must have pass_lvl >= 6.50 m
    for br_name in ("cầu trường tiền", "cầu phú xuân", "cầu gia hội", "cầu đông ba"):
        br = roads[(roads["name"].fillna("").str.lower() == br_name) & (roads["is_bridge"] == 1)]
        assert len(br) >= 1, f"Missing major bridge span: {br_name}"
        assert (br["pass_lvl"] >= ROAD_PASS_LEVEL_RULES_M["high_bridge"]).all()

    # Dry road network is 1 connected component; removing Phu Luu disconnects Con Hen
    graph = nx.Graph()
    for r in roads.itertuples():
        coords = list(r.geometry.coords)
        u = (round(coords[0][0], 2), round(coords[0][1], 2))
        v = (round(coords[-1][0], 2), round(coords[-1][1], 2))
        assert u != v
        graph.add_edge(u, v, name=str(r.name or "").lower(), subzone=r.subzone)
    assert nx.number_connected_components(graph) == 1

    con_hen_nodes = {
        n
        for u, v, d in graph.edges(data=True)
        if d["subzone"] == "con_hen" and d["name"] != "cầu phú lưu"
        for n in (u, v)
    }
    mainland_nodes = {
        n for u, v, d in graph.edges(data=True) if d["subzone"] == "phu_hoi_vy_da" for n in (u, v)
    }
    sample_ch = next(iter(con_hen_nodes))
    sample_ml = next(iter(mainland_nodes))
    assert nx.has_path(graph, sample_ch, sample_ml)

    graph_no_pl = graph.copy()
    graph_no_pl.remove_edges_from(
        [(u, v) for u, v, d in graph.edges(data=True) if d["name"] == "cầu phú lưu"]
    )
    assert not nx.has_path(graph_no_pl, sample_ch, sample_ml), (
        "Removing Phu Luu Bridge must disconnect Con Hen main road access!"
    )


def test_road_cut_requires_connected_water_except_bridges() -> None:
    # A low pocket behind a ridge stays dry until the ridge is overtopped.
    dem = np.array([[0., 4., 1.], [4., 3., 1.]])
    levels = connected_flood_levels(dem, dem == 0)
    assert levels[0, 2] == 3.0  # diagonal route
    assert not road_is_cut(2.9, 1.35, 3.0, 0)
    assert road_is_cut(3.0, 1.35, 3.0, 0)
    assert not road_is_cut(4.0, 4.1, 3.0, 0)
    assert road_is_cut(2.05, 2.05, 3.0, 1)
    assert not road_is_cut(0.0, 0.0, 0.0, 0)
    # Touching the source cell at one endpoint is insufficient.
    line = gpd.GeoSeries([sh.LineString([(1, 1), (1.5, 0.5)])])
    assert road_wet_levels(line, levels, from_origin(0, 2, 1, 1))[0] == 3.0


def test_exported_road_levels_match_independent_flood_fill() -> None:
    header, dem = _read_esri_ascii(GIS_DEM_PATH)
    size = header["cellsize"]
    transform = from_origin(header["xllcorner"], header["yllcorner"] + len(dem) * size, size, size)
    river = gpd.read_file(GIS_RIVER_PATH)
    touched = rasterize(river[river.is_source == 1].geometry, out_shape=dem.shape,
                        transform=transform, all_touched=True)
    sources = (touched == 1) & (dem <= RIVER_CARVE_MAX_ELEV_M + 0.001)
    roads = gpd.read_file(GIS_ROADS_PATH)
    assert np.isfinite(roads.wet_lvl).all()
    for h in (2.91, 3.39, 3.50, 3.865465, 4.30, 5.05, 4.22):
        wet = binary_propagation(sources, structure=np.ones((3, 3)), mask=dem <= h)
        area = sh.union_all([sh.geometry.shape(poly) for poly, _ in shapes(
            wet.astype("uint8"), mask=wet, transform=transform
        )])
        touches_water = roads.intersection(area).length > 0
        expected = (h >= roads.pass_lvl) & ((roads.is_bridge == 1) | touches_water)
        actual = [road_is_cut(h, e.pass_lvl, e.wet_lvl, e.is_bridge) for e in roads.itertuples()]
        assert np.array_equal(expected, actual), f"Road mismatch at {h} m"
        # The regression criterion is physical overlap, independent of regenerated road IDs.
        assert not (np.asarray(actual) & (roads.is_bridge == 0) & ~touches_water).any()


def test_dem_fabdem_checkpoints_and_six_rescue_centers() -> None:
    assert GIS_DEM_PATH.exists() and GIS_DEM_PRJ_PATH.exists()
    assert DEM_RAW_BACKUP_PATH.exists()

    header, dem_final = _read_esri_ascii(GIS_DEM_PATH)
    header_raw, dem_raw = _read_esri_ascii(DEM_RAW_BACKUP_PATH)
    assert header == header_raw
    assert header["cellsize"] == DEM_CELLSIZE_M == 25.0
    assert not np.any(dem_final == header["nodata_value"])
    assert not np.any(dem_raw == header_raw["nodata_value"])
    assert "PROJCS" in GIS_DEM_PRJ_PATH.read_text(encoding="ascii")

    # Verify DEM extent fully covers Con Hen northern tip (16.48868 N)
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
    x_tip, y_tip = to_utm.transform(107.5931, 16.48868)
    nrows, ncols = dem_final.shape
    xmin, ymin = header["xllcorner"], header["yllcorner"]
    xmax = xmin + ncols * header["cellsize"]
    ymax = ymin + nrows * header["cellsize"]
    assert xmin <= x_tip <= xmax and ymin <= y_tip <= ymax

    # Connected river cells carved <= 0.50 m; land cells untouched (dem_final == dem_raw)
    river = gpd.read_file(GIS_RIVER_PATH)
    conn_rivers = river[river["is_source"] == 1]
    transform = from_origin(xmin, ymax, header["cellsize"], header["cellsize"])
    river_interior = rasterize(
        [(unary_union(conn_rivers.geometry), 1)],
        out_shape=dem_final.shape,
        transform=transform,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    assert dem_final[river_interior].max() <= RIVER_CARVE_MAX_ELEV_M + 1e-3

    # Any cell where dem_final < dem_raw must be <= 0.50 m (never lowered dry streets!)
    modified = np.abs(dem_final - dem_raw) > 1e-4
    assert modified.any()
    assert dem_final[modified].max() <= RIVER_CARVE_MAX_ELEV_M + 1e-3

    # 5 DEM checkpoints + Chuong Duong 08h30 comparison + vertical datum notes in metadata
    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    cps = meta["dem"]["checkpoints"]
    assert set(cps.keys()) == {"dap_da", "chuong_duong", "cho_dong_ba", "con_hen", "nguyen_cong_tru"}
    assert "comparison_oct2025_0830" in cps["chuong_duong"]
    assert "vertical_datum_verification" in meta["dem"]

    # 6 rescue centers across both riverbanks, capacities 180-300, road accessible
    centers = gpd.read_file(GIS_RESCUE_CENTERS_PATH)
    roads = gpd.read_file(GIS_ROADS_PATH)
    road_union = unary_union(roads.geometry)
    assert len(centers) == NUM_RESCUE_CENTERS == 6
    assert {"rc_id", "name", "elev_m", "capacity"}.issubset(centers.columns)
    assert (centers["capacity"] >= RESCUE_CENTER_CAPACITY_MIN).all()
    assert (centers["capacity"] <= RESCUE_CENTER_CAPACITY_MAX).all()
    assert 1080 <= int(centers["capacity"].sum()) <= 1800
    assert (centers.geometry.distance(road_union) <= 150.0).all()

    rc_meta = meta["rescue_centers"]
    assert rc_meta["north_bank_count"] == 3 and rc_meta["south_bank_count"] == 3
    assert len(rc_meta["details"]) == 6
    rc_names = set(centers["name"].tolist())
    assert "Trường THPT Nguyễn Huệ" in rc_names
    assert "Trường THPT Nguyễn Trường Tộ" in rc_names
    assert all(d["src_type"] != "hospital" for d in rc_meta["details"])
    for detail in rc_meta["details"]:
        assert detail["address_post_2025"].endswith("TP. Huế")
        assert detail["usability_by_stage"]["0.00m"]["road_access_open"] is True
        assert detail["usability_by_stage"]["2.91m"]["route_via_phu_luu"] is True
        assert detail["usability_by_stage"]["3.50m"]["road_access_open"] is True
        assert detail["usability_by_stage"]["3.50m"]["route_via_phu_luu"] is False
        assert detail["usability_by_stage"]["4.30m"]["ground_dry"] is True
        approach = roads.set_index("road_id").loc[detail["access_road_id"]]
        for key, state in detail["usability_by_stage"].items():
            assert state["road_access_open"] == (not road_is_cut(
                float(key[:-1]), approach.pass_lvl, approach.wet_lvl, approach.is_bridge
            ))


# ------------------------------------------------------------------------------
# 4. Hydrograph flood curves, official bulletins, and GAMA sync
# ------------------------------------------------------------------------------


def test_flood_curves_pchip_and_gama_sync() -> None:
    for flood in FLOOD_SCENARIOS:
        path = FLOOD_CURVE_PATHS[flood]
        synced = GAMA_INCLUDES_DIR / path.name
        assert path.exists() and synced.exists()
        assert path.read_bytes() == synced.read_bytes()

        df = pd.read_csv(path)
        assert list(df.columns) == ["minute", "water_level_m"]
        assert len(df) == SIM_TOTAL_MINUTES + 1 == 901
        assert df["minute"].tolist() == list(range(SIM_TOTAL_MINUTES + 1))
        assert not df.isna().any().any()

        # Verify exact match at every in-window observed Kim Long knot
        for knot in KIM_LONG_KNOTS[flood]:
            m = int(knot["minute"])
            if 0 <= m <= SIM_TOTAL_MINUTES:
                val = float(df.loc[m, "water_level_m"])
                assert math.isclose(val, float(knot["water_level_m"]), abs_tol=1e-4), (
                    f"{flood} minute {m}: got {val}, expected {knot['water_level_m']}"
                )

    # Event-specific hydrological checks (Plan Section 6)
    df_oct = pd.read_csv(FLOOD_CURVE_PATHS["oct2025"])
    assert (df_oct["water_level_m"].diff().dropna() >= -1e-9).all()
    assert math.isclose(float(df_oct.loc[0, "water_level_m"]), 2.91, abs_tol=1e-4)
    assert math.isclose(float(df_oct.loc[900, "water_level_m"]), 5.05, abs_tol=1e-4)

    df_nov = pd.read_csv(FLOOD_CURVE_PATHS["nov2023"])
    assert math.isclose(float(df_nov.loc[0, "water_level_m"]), 3.87, abs_tol=0.01)
    assert math.isclose(float(df_nov.loc[900, "water_level_m"]), 4.22, abs_tol=0.01)
    assert int(df_nov["water_level_m"].idxmax()) == 720
    assert math.isclose(float(df_nov.loc[720, "water_level_m"]), 4.34, abs_tol=1e-4)
    assert (df_nov.loc[720:, "water_level_m"].diff().dropna() < 0).all()


def test_official_bulletins_and_gama_sync() -> None:
    # Publication times verified on the linked pages, not the numeric parts of URLs.
    times = {
        "oct2025": ["25T21:00", "27T08:07", "27T07:59", "27T09:00",
                    "27T11:41", "27T10:49", "27T14:26", "27T18:26"],
        "nov2023": ["14T19:21", "14T22:58", "15T10:01", "15T10:34", "15T10:13", "15T19:01"],
    }
    for flood in FLOOD_SCENARIOS:
        path = OFFICIAL_BULLETINS_PATHS[flood]
        synced = GAMA_INCLUDES_DIR / path.name
        assert path.exists() and synced.exists()
        assert path.read_bytes() == synced.read_bytes()

        df = pd.read_csv(path, encoding="utf-8")
        assert list(df.columns) == OFFICIAL_BULLETIN_COLUMNS
        assert len(df) == len(times[flood])
        start = pd.Timestamp("2025-10-27" if flood == "oct2025" else "2023-11-15",
                             tz="Asia/Ho_Chi_Minh").replace(hour=SIM_START_HOUR_VN)
        actual = pd.to_datetime(df.sort_values("bulletin_id").issued_at)
        assert actual.dt.strftime("%dT%H:%M").tolist() == times[flood]
        assert not df.source_url.str.contains("ngap-lut-28-10|FileUpload/2024-05").any()
        assert not df.isna().any().any()
        assert df["bulletin_id"].nunique() == len(df)
        # Must include at least one pre-05h warning (issued_min < 0)
        assert (df["issued_min"] < 0).any(), f"Expected pre-05h bulletin in {path.name}"
        # Issued times must be sorted chronologically and observed_at <= issued_at
        assert df["issued_min"].is_monotonic_increasing
        for r in df.itertuples():
            obs = pd.Timestamp(r.observed_at)
            iss = pd.Timestamp(r.issued_at)
            val = pd.Timestamp(r.valid_at)
            assert obs <= iss <= val
            assert (iss - start).total_seconds() == r.issued_min * 60
            if r.bulletin_id != "OCT25_B01":
                assert "Giả định phát theo giờ đăng bài" in r.time_note


def test_gis_license_files_are_in_repository() -> None:
    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    licenses = meta["licenses_and_attribution"]
    notices = (PROJECT_ROOT / licenses["notices"]).read_text(encoding="utf-8")
    for term in ("OpenStreetMap", "CDLA-Permissive-2.0", "CC BY-NC-SA 4.0", "WorldDEM-30"):
        assert term in notices
    assert "2.1. A Data Recipient may share Data" in (
        PROJECT_ROOT / licenses["cdla_text"]
    ).read_text(encoding="utf-8")


# ------------------------------------------------------------------------------
# 5. Preview GAML, overview figure, archive preservation, and Hanoi cleanup
# ------------------------------------------------------------------------------


def test_preview_gaml_overview_and_hanoi_cleanup() -> None:
    assert GIS_OVERVIEW_FIGURE_PATH.exists()
    assert GIS_OVERVIEW_FIGURE_PATH.stat().st_size > 100_000

    preview_path = GAMA_MODELS_DIR / "preview.gaml"
    assert preview_path.exists()
    gaml_text = preview_path.read_text(encoding="utf-8")
    assert "type: java2D" in gaml_text
    assert "preview_water_level" in gaml_text
    assert "do pause;" in gaml_text
    assert "refresh: false" in gaml_text
    assert "dyke.shp" not in gaml_text

    # Hanoi GIS backup archived safely
    assert ARCHIVE_HANOI_GIS_DIR.exists()
    assert (ARCHIVE_HANOI_GIS_DIR / "dyke.shp").exists()
    assert (ARCHIVE_HANOI_GIS_DIR / "gis_metadata.json").exists()

    # Legacy Hanoi artifacts removed from active pipeline paths
    for legacy_path in (
        PROJECT_ROOT / "src" / "prepare_gis_hanoi.py",
        RAW_DATA_DIR / "vn_yagi_zeroshot_50.csv",
        GAMA_INPUTS_DIR / "flood_curve_moderate.csv",
        GAMA_INPUTS_DIR / "flood_curve_extreme.csv",
        GAMA_INCLUDES_DIR / "flood_curve_moderate.csv",
        GAMA_INCLUDES_DIR / "flood_curve_extreme.csv",
        GAMA_INCLUDES_DIR / "dyke.shp",
        FIGURES_DIR / "gis_00_study_area_overview.png",
    ):
        assert not legacy_path.exists(), f"Legacy Hanoi file still in active path: {legacy_path}"


# ------------------------------------------------------------------------------
# 6. Phase 2 — Classical 5-fold CV, XLM-R checkpoint, validation locking & figures
# ------------------------------------------------------------------------------


def test_classical_5fold_cv_and_saved_pipelines() -> None:
    assert CV_RESULTS_PATH.exists(), "Missing results/ml/cv_results.csv"
    cv_df = pd.read_csv(CV_RESULTS_PATH, encoding="utf-8")
    assert set(cv_df["model"]) == set(CLASSICAL_MODEL_NAMES)
    assert len(cv_df) == len(CLASSICAL_MODEL_NAMES) == 4
    assert (cv_df["n_folds"] == CV_FOLDS).all()
    assert not cv_df.isna().any().any()
    assert ((cv_df["f1_macro_mean"] > 0.40) & (cv_df["f1_macro_mean"] <= 1.0)).all()
    assert (cv_df["f1_macro_std"] >= 0.0).all()

    folds_path = ML_RESULTS_DIR / "cv_folds_detail.csv"
    assert folds_path.exists()
    folds_df = pd.read_csv(folds_path, encoding="utf-8")
    assert len(folds_df) == len(CLASSICAL_MODEL_NAMES) * CV_FOLDS == 20

    # Verify statistical balanced class weights N / (K * N_c) recorded from train.csv
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    meta = json.loads((ML_RESULTS_DIR / "classical_train_meta.json").read_text(encoding="utf-8"))
    n_train = len(train_df)
    k = len(LABEL_NAMES)
    for lbl in LABEL_NAMES:
        n_c = int((train_df["label"] == lbl).sum())
        expected_w = n_train / (k * n_c)
        assert math.isclose(meta["class_weights_balanced_train"][lbl], expected_w, rel_tol=1e-4)

    # Verify all 4 joblib pipelines load, retain exact TF-IDF params, and output valid 5-class probabilities
    sample_texts = ["flood water rising need rescue boat", "hello how are you today"]
    for m in CLASSICAL_MODEL_NAMES:
        artifact = CLASSICAL_MODELS_DIR / f"{m}.joblib"
        assert artifact.exists(), f"Missing classical model artifact: {artifact}"
        pipe = joblib.load(artifact)
        vec = pipe.named_steps["tfidf"]
        assert tuple(vec.ngram_range) == tuple(TFIDF_PARAMS["ngram_range"])
        assert vec.max_features == TFIDF_PARAMS["max_features"]
        assert vec.sublinear_tf == TFIDF_PARAMS["sublinear_tf"]
        assert vec.min_df == TFIDF_PARAMS["min_df"]

        probs = pipe.predict_proba(sample_texts)
        assert probs.shape == (len(sample_texts), len(LABEL_NAMES))
        assert np.all(probs >= 0.0) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_xlmr_local_checkpoint() -> None:
    if not TRANSFORMER_MODEL_DIR.exists():
        pytest.skip("Optional XLM-R weights are excluded from Git. Install the original checkpoint to verify it.")
    assert (TRANSFORMER_MODEL_DIR / "config.json").exists()
    cfg = json.loads((TRANSFORMER_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    assert len(cfg["id2label"]) == len(LABEL_NAMES) == 5
    assert cfg["label2id"] == LABEL_TO_ID
    meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))
    if meta["selected_model"] == "xlm_roberta":
        assert checkpoint_checksums(TRANSFORMER_MODEL_DIR) == meta["checkpoint_sha256"]


def test_xlmr_training_history_and_sqrt_weights() -> None:
    hist_path = ML_RESULTS_DIR / "xlmr_train_history.json"
    assert hist_path.exists()
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    assert hist["actual_config"]["max_length"] == 128
    assert hist["actual_config"]["epochs"] == 4
    assert hist["actual_config"]["effective_batch_size"] == 32
    assert 1 <= int(hist["best_epoch"]) <= 4
    assert len(hist["epoch_history"]) == 4

    # Verify CrossEntropyLoss used exact sqrt(N / (K * N_c)) on train.csv
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    n_train = len(train_df)
    k = len(LABEL_NAMES)
    for lbl in LABEL_NAMES:
        n_c = int((train_df["label"] == lbl).sum())
        expected_sqrt = math.sqrt(n_train / (k * n_c))
        assert math.isclose(hist["class_weights_sqrt_train"][lbl], expected_sqrt, rel_tol=1e-4)


def test_validation_locking_test_predictions_vn_zeroshot_and_figures() -> None:
    val_comp = pd.read_csv(VAL_COMPARISON_PATH, encoding="utf-8")
    test_comp = pd.read_csv(TEST_COMPARISON_PATH, encoding="utf-8")
    vn_res = pd.read_csv(VN_ZEROSHOT_RESULTS_PATH, encoding="utf-8")
    vn_preds = pd.read_csv(VN_ZEROSHOT_PREDS_PATH, encoding="utf-8")
    best_meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))

    assert set(val_comp["model"]) == set(ALL_MODEL_NAMES)
    assert set(test_comp["model"]) == set(ALL_MODEL_NAMES)

    # CV std reported ONLY for models that actually ran CV (4 classical, NaN for XLM-R)
    for m in CLASSICAL_MODEL_NAMES:
        row_v = val_comp[val_comp["model"] == m].iloc[0]
        assert bool(row_v["ran_5fold_cv"]) is True
        assert np.isfinite(row_v["cv_f1_macro_std"])
        assert pd.isna(row_v["gpu_latency_sec_per_1000"])
    xlmr_v = val_comp[val_comp["model"] == "xlm_roberta"].iloc[0]
    assert bool(xlmr_v["ran_5fold_cv"]) is False
    assert pd.isna(xlmr_v["cv_f1_macro_std"])
    assert float(xlmr_v["cpu_latency_sec_per_1000"]) > 0.0

    # Validation-based locking contract (Plan Section 6):
    # Perturbing test or Vietnamese metrics CANNOT change select_best_model(val_comp).
    selection = select_best_model(val_comp)
    assert best_meta["locked_before_test"] is True
    assert best_meta["selection_split"] == "val.csv"
    assert best_meta["selected_model"] == selection["selected_model"]
    assert best_meta["checkpoint_sha256"]
    assert all(len(digest) == 64 for digest in best_meta["checkpoint_sha256"].values())
    if selection["model_type"] == "classical":
        assert checkpoint_checksums(PROJECT_ROOT / best_meta["model_path"]) == best_meta["checkpoint_sha256"]
    assert int(test_comp["is_locked_best"].sum()) == 1
    assert test_comp.loc[test_comp["is_locked_best"], "model"].iloc[0] == best_meta["selected_model"]

    # Unit-test tie-breaking rules of select_best_model (F1-macro -> Recall help_shelter -> CPU latency)
    synth_val = pd.DataFrame(
        [
            {"model": "m_low_f1", "f1_macro": 0.70, "recall_help_shelter": 0.99, "cpu_latency_sec_per_1000": 0.01},
            {"model": "m_tie_slow", "f1_macro": 0.80, "recall_help_shelter": 0.85, "cpu_latency_sec_per_1000": 5.00},
            {"model": "m_tie_fast", "f1_macro": 0.80, "recall_help_shelter": 0.85, "cpu_latency_sec_per_1000": 0.20},
            {"model": "m_tie_low_rec", "f1_macro": 0.80, "recall_help_shelter": 0.80, "cpu_latency_sec_per_1000": 0.05},
        ]
    )
    assert select_best_model(synth_val)["selected_model"] == "m_tie_fast"

    # Changing test_comp / vn_res arbitrarily does not touch select_best_model(val_comp)
    fake_test = test_comp.copy()
    fake_test["f1_macro"] = 0.01
    fake_vn = vn_res.copy()
    fake_vn["f1_macro"] = 0.01
    assert select_best_model(val_comp)["selected_model"] == best_meta["selected_model"]

    # Vietnamese 50-sentence auxiliary test coverage
    expected_vn_models = {"xlm_roberta"}
    if best_meta["selected_model"] != "xlm_roberta":
        expected_vn_models.add(best_meta["selected_model"])
    assert set(vn_res["model"]) == expected_vn_models
    assert (vn_res["n_samples"] == VN_ZEROSHOT_TOTAL).all()
    assert len(vn_preds) == len(expected_vn_models) * VN_ZEROSHOT_TOTAL

    # Locked test predictions contract (data/processed/test_predictions_best.csv)
    verify_predictions()
    test_raw = pd.read_csv(TEST_PATH, encoding="utf-8")
    preds = pd.read_csv(TEST_PREDICTIONS_BEST_PATH, encoding="utf-8")
    assert len(preds) == len(test_raw) == 3884
    assert (preds["id"].to_numpy() == test_raw["id"].to_numpy()).all()
    assert (preds["true_label"].to_numpy() == test_raw["label"].to_numpy()).all()
    assert (preds["true_priority"].to_numpy() == test_raw["priority"].to_numpy()).all()

    prob_cols = [f"prob_{lbl}" for lbl in LABEL_NAMES]
    prob_mat = preds[prob_cols].to_numpy(dtype=np.float64)
    assert np.all(prob_mat >= 0.0) and np.allclose(prob_mat.sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(preds["confidence"].to_numpy(), prob_mat.max(axis=1), atol=1e-5)
    argmax_labels = [ID_TO_LABEL[int(i)] for i in np.argmax(prob_mat, axis=1)]
    assert preds["pred_label"].tolist() == argmax_labels

    recomputed_prios = [
        compute_ml_triage_priority(lbl, txt)
        for lbl, txt in zip(preds["pred_label"].tolist(), preds["text_raw"].astype(str).tolist())
    ]
    assert preds["pred_priority"].tolist() == recomputed_prios
    reported = pd.read_csv(TRIAGE_METRICS_PATH)
    pd.testing.assert_frame_equal(reported, triage_metrics(preds), atol=5e-7, rtol=0)

    # All 5 ML figures exported at 300 DPI
    for key, fig_path in ML_FIGURE_PATHS.items():
        assert fig_path.exists(), f"Missing ML figure {key}: {fig_path}"
        assert fig_path.stat().st_size > 40_000, f"ML figure {key} unexpectedly small"
        with Image.open(fig_path) as im:
            dpi_x, dpi_y = im.info.get("dpi", (0, 0))
            assert round(dpi_x) >= 299 and round(dpi_y) >= 299, f"{key} DPI={dpi_x}x{dpi_y} < 300"


# ------------------------------------------------------------------------------
# 7. Phase 2 — Road-to-shelter graph parity, households, incidents & crowd streams
# ------------------------------------------------------------------------------


def test_road_shelter_disconnect_matches_networkx_and_oct2025_milestones() -> None:
    roads = gpd.read_file(GIS_ROADS_PATH)
    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    shelter_access = {int(d["access_road_id"]) for d in meta["rescue_centers"]["details"]}
    disc = compute_road_shelter_disconnect_stages(roads, shelter_access)

    def _pt(p: tuple[float, float]) -> tuple[float, float]:
        return (round(float(p[0]), 2), round(float(p[1]), 2))

    # Compare fast Union-Find disconnect thresholds against brute-force NetworkX across stages
    for h in (0.0, 2.91, 3.38, 3.39, 3.50, 3.64, 3.65, 3.87, 4.30, 5.05):
        g = nx.Graph()
        open_edges: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        shelter_nodes: set[tuple[float, float]] = set()
        for r in roads.itertuples():
            if not road_is_cut(h, r.pass_lvl, r.wet_lvl, r.is_bridge):
                coords = list(r.geometry.coords)
                u, v = _pt(coords[0]), _pt(coords[-1])
                g.add_edge(u, v, road_id=int(r.road_id))
                open_edges[int(r.road_id)] = (u, v)
                if int(r.road_id) in shelter_access:
                    shelter_nodes.add(u)
                    shelter_nodes.add(v)
        reachable_nodes: set[tuple[float, float]] = set()
        for sn in shelter_nodes:
            if sn in g and sn not in reachable_nodes:
                reachable_nodes.update(nx.node_connected_component(g, sn))
        for r in roads.itertuples():
            rid = int(r.road_id)
            expected_conn = (rid in open_edges) and (open_edges[rid][0] in reachable_nodes)
            actual_conn = (h <= 0.0) or (h < disc[rid])
            assert actual_conn == expected_conn, f"Shelter connectivity mismatch for road {rid} at H={h}"

    # Verify Phase-1 transition note #3 on oct2025 (offset=0.0):
    # Road 832 (Nguyen Sinh Cung) cuts at minute 95 -> Con Hen/Phu Luu lose shelter route;
    # Phu Luu (road 887) reaches pass_lvl=3.65 at minute 155.
    oct_curve = pd.read_csv(FLOOD_CURVE_PATHS["oct2025"])["water_level_m"].to_numpy()
    r832 = roads[roads["road_id"] == 832].iloc[0]
    r887 = roads[roads["road_id"] == 887].iloc[0]
    min_cut_832 = next(m for m, h in enumerate(oct_curve) if road_is_cut(h, r832.pass_lvl, r832.wet_lvl, r832.is_bridge))
    min_cut_887 = next(m for m, h in enumerate(oct_curve) if road_is_cut(h, r887.pass_lvl, r887.wet_lvl, r887.is_bridge))
    min_disc_887 = next(m for m, h in enumerate(oct_curve) if h >= disc[887])
    assert min_cut_832 == 95
    assert min_disc_887 == 95
    assert min_cut_887 == 155


def test_households_conservation_dem_precision_and_rng_isolation() -> None:
    fp_df = pd.read_csv(BUILDINGS_FOOTPRINTS_PATH, encoding="utf-8").set_index("footprint_id")
    header_raw, dem_raw = _read_esri_ascii(DEM_RAW_BACKUP_PATH)
    size = header_raw["cellsize"]
    transform = from_origin(
        header_raw["xllcorner"], header_raw["yllcorner"] + len(dem_raw) * size, size, size
    )

    for seed in SIM_SEEDS:
        scen_oct = scenario_name("oct2025", seed, 0.0, "base")
        scen_nov = scenario_name("nov2023", seed, 0.0, "base")
        p_oct = GAMA_INPUTS_DIR / scen_oct / "households.csv"
        p_nov = GAMA_INPUTS_DIR / scen_nov / "households.csv"
        assert p_oct.exists() and p_nov.exists()
        # Same seed -> byte-identical households across oct2025 & nov2023 (isolated population RNG)
        assert p_oct.read_bytes() == p_nov.read_bytes()

        hh = pd.read_csv(p_oct, encoding="utf-8")
        assert list(hh.columns) == HOUSEHOLD_COLUMNS
        assert not hh.isna().any().any()
        assert len(hh) == NB_HOUSEHOLDS == 1000
        assert int(hh["household_size"].sum()) == NB_SIMULATED_PEOPLE == 3656
        assert hh["household_size"].value_counts().to_dict() == HOUSEHOLD_SIZE_COUNTS_1000
        assert int(hh["vulnerable"].sum()) == NB_VULNERABLE_HOUSEHOLDS == 15
        assert set(hh["subzone"]) == set(SUBZONES)

        # No non-residential amenity footprint chosen
        linked_am = fp_df.loc[hh["footprint_id"], "osm_amenity"].fillna("").astype(str).str.strip().str.lower()
        assert (~linked_am.isin(set(NON_RESIDENTIAL_AMENITIES))).all()
        assert (linked_am == "").all()

        # Full coordinate precision (Phase-1 transition note #1): DEM cell & elev_m exact match!
        rows, cols = rowcol(transform, hh["home_x"].to_numpy(), hh["home_y"].to_numpy())
        assert np.array_equal(rows, hh["dem_row"].to_numpy())
        assert np.array_equal(cols, hh["dem_col"].to_numpy())
        assert np.array_equal(dem_raw[rows, cols], hh["home_elev_m"].to_numpy())

        # Shared footprint asset conservation (never double-count home_area_m2) & consistent refuge
        for fid, grp in hh.groupby("footprint_id"):
            assert math.isclose(float(grp["asset_area_m2"].sum()), float(grp["home_area_m2"].iloc[0]), abs_tol=0.05)
            assert grp["has_upper_refuge"].nunique() == 1
            assert grp["refuge_floor_elev_m"].nunique() == 1

    # Also verify households identical across datum offsets & delay profiles for sensitivity seeds
    for seed in SENSITIVITY_SEEDS:
        base_bytes = (GAMA_INPUTS_DIR / scenario_name("oct2025", seed, 0.0, "base") / "households.csv").read_bytes()
        for off in (-0.30, 0.30):
            assert (GAMA_INPUTS_DIR / scenario_name("oct2025", seed, off, "base") / "households.csv").read_bytes() == base_bytes
        for dprof in ("fast", "slow"):
            assert (GAMA_INPUTS_DIR / scenario_name("oct2025", seed, 0.0, dprof) / "households.csv").read_bytes() == base_bytes


def test_incidents_receding_water_and_offset_delay_invariants() -> None:
    # 1. Check oct2025 seed 42 physical milestones & nov2023 pre-existing + receding water
    inc_oct = pd.read_csv(GAMA_INPUTS_DIR / scenario_name("oct2025", 42, 0.0, "base") / "incidents.csv")
    inc_nov = pd.read_csv(GAMA_INPUTS_DIR / scenario_name("nov2023", 42, 0.0, "base") / "incidents.csv")
    assert list(inc_oct.columns) == INCIDENT_COLUMNS
    assert list(inc_nov.columns) == INCIDENT_COLUMNS

    dap_da_oct = inc_oct[(inc_oct["target_id"] == "RD_0610") & (inc_oct["service_type"] == "close_road")].iloc[0]
    assert int(dap_da_oct["pre_existing"]) == 1 and int(dap_da_oct["onset_minute"]) == 0
    r832_oct = inc_oct[(inc_oct["target_id"] == "RD_0832") & (inc_oct["service_type"] == "close_road")].iloc[0]
    assert int(r832_oct["onset_minute"]) == 95
    pl_oct = inc_oct[(inc_oct["target_id"] == "RD_0887") & (inc_oct["service_type"] == "close_road")].iloc[0]
    assert int(pl_oct["onset_minute"]) == 155

    # nov2023 starts above BD III (3.87 m) -> substantial pre-existing incidents AND receding water reopens some!
    assert int(inc_nov["pre_existing"].sum()) > int(inc_oct["pre_existing"].sum())
    assert (inc_nov["end_minute"] < SIM_TOTAL_MINUTES).any(), "Expected receding water in nov2023 to resolve some incidents before minute 900"

    # 2. Datum offset sensitivity invariants (-0.30, 0.0, +0.30) on oct2025 seed 42
    inc_m30 = pd.read_csv(GAMA_INPUTS_DIR / scenario_name("oct2025", 42, -0.30, "base") / "incidents.csv")
    inc_p30 = pd.read_csv(GAMA_INPUTS_DIR / scenario_name("oct2025", 42, 0.30, "base") / "incidents.csv")
    assert len(inc_m30) <= len(inc_oct) <= len(inc_p30)

    aud_m30 = pd.read_csv(EVENT_AUDIT_DIR / f"{scenario_name('oct2025', 42, -0.30, 'base')}.csv")
    aud_000 = pd.read_csv(EVENT_AUDIT_DIR / f"{scenario_name('oct2025', 42, 0.0, 'base')}.csv")
    aud_p30 = pd.read_csv(EVENT_AUDIT_DIR / f"{scenario_name('oct2025', 42, 0.30, 'base')}.csv")

    a0 = aud_000.set_index("report_id")
    am = aud_m30.set_index("report_id")
    ap = aud_p30.set_index("report_id")
    assert list(a0.index) == list(am.index) == list(ap.index)

    # For matched reports that persist at -0.30 or +0.30: same target & coords, monotonic onset_minute!
    for rep_id, r0 in a0[a0["true_label"] != "irrelevant"].iterrows():
        rm = am.loc[rep_id]
        rp = ap.loc[rep_id]
        assert rm["target_id"] == r0["target_id"] == rp["target_id"]
        assert math.isclose(float(rm["target_x"]), float(r0["target_x"]), abs_tol=1e-6)
        assert math.isclose(float(rp["target_x"]), float(r0["target_x"]), abs_tol=1e-6)
        if rm["outcome_ml"] != "no_incident_at_offset":
            assert int(rm["onset_minute"]) >= int(r0["onset_minute"])
        else:
            assert int(rm["in_ml_stream"]) == 0 and int(rm["in_oracle_stream"]) == 0
        if rp["outcome_ml"] != "no_incident_at_offset":
            assert int(rp["onset_minute"]) <= int(r0["onset_minute"])

    # 3. Delay profile sensitivity invariants (fast / base / slow) on oct2025 seed 42
    inc_fast = (GAMA_INPUTS_DIR / scenario_name("oct2025", 42, 0.0, "fast") / "incidents.csv").read_bytes()
    inc_base = (GAMA_INPUTS_DIR / scenario_name("oct2025", 42, 0.0, "base") / "incidents.csv").read_bytes()
    inc_slow = (GAMA_INPUTS_DIR / scenario_name("oct2025", 42, 0.0, "slow") / "incidents.csv").read_bytes()
    assert inc_fast == inc_base == inc_slow

    af = pd.read_csv(EVENT_AUDIT_DIR / f"{scenario_name('oct2025', 42, 0.0, 'fast')}.csv").set_index("report_id")
    ab = aud_000.set_index("report_id")
    as_ = pd.read_csv(EVENT_AUDIT_DIR / f"{scenario_name('oct2025', 42, 0.0, 'slow')}.csv").set_index("report_id")
    assert (af["target_id"] == ab["target_id"]).all() and (ab["target_id"] == as_["target_id"]).all()
    assert (af["pred_label"] == ab["pred_label"]).all() and (ab["pred_label"] == as_["pred_label"]).all()
    # Monotonic receipt times for all primary & social reports across fast <= base <= slow
    non_dup = ab["is_duplicate"] == 0
    assert (af.loc[non_dup, "received_minute"] <= ab.loc[non_dup, "received_minute"]).all()
    assert (ab.loc[non_dup, "received_minute"] <= as_.loc[non_dup, "received_minute"]).all()


def test_sos_report_clock_starts_when_refuge_is_lost() -> None:
    # The physical need exists from minute 0. A neighbour reporting a vulnerable
    # household still follows the original clock, as does a home without refuge.
    incidents = pd.DataFrame([
        dict(incident_id=f"I{j}", target_id=f"H{j}", service_type="help_shelter",
             true_priority=3, onset_minute=0, end_minute=90, pre_existing=1)
        for j in range(3)
    ])
    plan = [
        dict(report_id=f"R{j}", source_msg_id=j, bound_target_id=f"H{j}",
             bound_target_type="household", bound_target_x=0., bound_target_y=0., bound_subzone="z",
             true_label="help_shelter", pred_label="help_shelter", true_priority=3, pred_priority=3,
             report_source="neighbor_for_vulnerable" if j == 2 else "self_or_witness",
             confidence=0.7, is_actionable_true=True, is_duplicate=0, u_delay=0., u_pre_obs=0.,
             u_obs_frac=0.5, sos_refuge_floor=3.2 if j == 0 else None)
        for j in range(3)
    ]
    stages = np.full(91, 3.1)
    stages[30:33] = 3.2
    ml, oracle, audit = materialize_event_streams(plan, incidents, "base", stages=stages)
    assert audit.onset_minute.tolist() == [0, 0, 0]
    assert audit.reportable_minute.tolist() == [30, 0, 0]
    # Water recedes after minute 32. A message already sent still arrives.
    assert audit.observed_minute.tolist() == [32, 0, 0]
    assert audit.received_minute.tolist() == [36, 6, 6]
    assert set(ml.report_id) == set(oracle.report_id) == {"R0", "R1", "R2"}
    ml, oracle, audit = materialize_event_streams(plan, incidents, "base", stages=stages - 0.3)
    assert set(ml.report_id) == set(oracle.report_id) == {"R1", "R2"}
    assert audit.loc[0, "outcome_ml"] == "no_sos_window_at_offset"
    assert audit.loc[0, "observed_minute"] == -1


def test_initial_clock_uses_reference_urgency_and_respects_end_minute() -> None:
    # A false negative still has a physical observation. Predicting an emergency
    # for an ordinary request cannot accelerate its clock.
    incidents = []
    plan = []
    for j, (tier, end) in enumerate([(3, 900), (3, 30), (2, 900)]):
        incidents.append(dict(
            incident_id=f"I{j}", target_id=f"H{j}", service_type="deliver_supply",
            true_priority=tier, onset_minute=0, end_minute=end, pre_existing=1,
        ))
        plan.append(dict(
            report_id=f"R{j}", source_msg_id=j, bound_target_id=f"H{j}",
            bound_target_type="household", bound_target_x=0., bound_target_y=0., bound_subzone="z",
            true_label="deliver_supply", pred_label="irrelevant" if j == 0 else "deliver_supply",
            true_priority=tier, pred_priority=0 if j == 0 else 3, report_source="self_or_witness",
            confidence=0.7, is_actionable_true=True, is_duplicate=0, u_delay=0., u_pre_obs=0.5,
            u_obs_frac=0.5, sos_refuge_floor=None,
        ))
    ml, oracle, audit = materialize_event_streams(plan, pd.DataFrame(incidents), "base", stages=np.ones(901))
    assert audit.observed_minute.tolist() == [60, 15, round(660 * 0.5 ** 1.8)]
    assert (audit.received_minute - audit.observed_minute).eq(6).all()
    assert "R0" in set(oracle.report_id) - set(ml.report_id)


def test_neighbour_uses_the_same_weight_and_clocks_are_independent() -> None:
    ctx = load_hue_gis_context()
    hh = generate_households(42, ctx)
    incidents = generate_incidents("oct2025", 0., hh, ctx, sim_seed=42)
    original = build_candidate_report_plan("oct2025", 42, hh, incidents, ctx)
    # Mark a selected household without upper refuge as vulnerable, leaving the
    # physical incidents unchanged. Make a witness available at the same site.
    ordinary = set(hh.loc[hh.vulnerable.eq(0) & hh.has_upper_refuge.eq(0), "household_id"])
    target = next(r["bound_target_id"] for r in original if r["true_label"] == "help_shelter"
                  and r["bound_target_id"] in ordinary)
    here = hh.household_id.eq(target)
    hh.loc[here, "vulnerable"] = 1
    incidents.loc[incidents.target_id.eq(target), "vulnerable_target"] = 1
    xy = ["home_x", "home_y"]
    witness = hh[hh.vulnerable.eq(0)].index[0]
    hh.loc[here, xy] = hh.loc[witness, xy].to_numpy()
    witnessed = build_candidate_report_plan("oct2025", 42, hh, incidents, ctx)
    assert [r["bound_target_id"] for r in witnessed] == [r["bound_target_id"] for r in original]
    assert all(r["report_source"] == "neighbor_for_vulnerable" for r in witnessed
               if r["bound_target_id"] == target and r["is_actionable_true"])

    hh.loc[here, xy] = [0., 0.]
    isolated = build_candidate_report_plan("oct2025", 42, hh, incidents, ctx)
    assert all(r["bound_target_id"] != target for r in isolated if r["is_actionable_true"])
    for a, b in zip(witnessed, isolated, strict=True):
        for key in ("report_id", "source_msg_id", "u_delay", "u_obs_frac", "u_dup_gap"):
            assert a[key] == b[key]
        if not a["is_duplicate"]:  # Duplicates inherit the selected parent's clock.
            assert a["u_pre_obs"] == b["u_pre_obs"]
        if a["true_label"] in ("irrelevant", "close_road"):
            assert a["bound_target_id"] == b["bound_target_id"]


def test_noise_locations_do_not_depend_on_predictions() -> None:
    ctx = load_hue_gis_context()
    households = generate_households(42, ctx)
    base = generate_incidents("oct2025", 0., households, ctx, sim_seed=42)

    def locations(label: str) -> dict:
        preds = ctx.best_preds_df.copy()
        preds.loc[preds.true_label.eq("irrelevant"), "pred_label"] = label
        plan = build_candidate_report_plan("oct2025", 42, households, base, replace(ctx, best_preds_df=preds))
        return {
            r["report_id"]: (r["bound_target_id"], r["bound_target_x"], r["bound_target_y"])
            for r in plan if r["true_label"] == "irrelevant"
        }

    locations_by_id = locations("irrelevant")
    assert locations_by_id == locations("close_road") == locations("help_shelter")
    assert {loc[0].split("_")[0] for loc in locations_by_id.values()} == {"HH", "RD"}
    # Neither an affected nor an unaffected address is ruled out in advance.
    potential = set(base.loc[base.service_type.eq("help_shelter"), "target_id"])
    homes = {t for t, _, _ in locations_by_id.values() if t.startswith("HH_")}
    assert homes & potential
    assert homes - potential


def test_rebuild_candidate_plan_and_offsets_in_memory() -> None:
    ctx = load_hue_gis_context()
    train = pd.read_csv(TRAIN_PATH)
    assert ctx.medical_supply_share == train.loc[train.label == "deliver_supply", "priority"].eq(3).mean()
    flood, seed = "oct2025", 42
    households = generate_households(seed, ctx)
    base = generate_incidents(flood, 0.0, households, ctx, sim_seed=seed)
    plan = build_candidate_report_plan(flood, seed, households, base, ctx)
    parents = {r["report_id"]: r for r in plan if not r["is_duplicate"]}
    for report in plan:
        if report["is_duplicate"]:
            parent = parents[report["parent_report_id"]]
            for key in ("bound_target_id", "true_label", "true_priority"):
                assert report[key] == parent[key]

    for offset in (0.0, -0.3, 0.3):
        actual = base if offset == 0 else generate_incidents(flood, offset, households, ctx, sim_seed=seed)
        shared = base.merge(actual, on=["target_id", "service_type"], validate="one_to_one")
        assert shared["true_priority_x"].equals(shared["true_priority_y"])
        ml, oracle, audit = materialize_event_streams(
            plan, actual, "base", stages=ctx.flood_curves[flood] + offset
        )
        scenario = scenario_name(flood, seed, offset, "base")
        bundle = GAMA_INPUTS_DIR / scenario
        for frame, path in (
            (ml, bundle / "crowd_events_ml.csv"),
            (oracle, bundle / "crowd_events_oracle.csv"),
            (audit, EVENT_AUDIT_DIR / f"{scenario}.csv"),
        ):
            pd.testing.assert_frame_equal(frame, pd.read_csv(path, keep_default_na=False))


def test_crowd_streams_causality_oracle_dedup_and_gama_sync() -> None:
    specs = default_phase4_scenario_specs()
    assert len(specs) == 22
    predictions = pd.read_csv(TEST_PREDICTIONS_BEST_PATH).set_index("id")
    summary = pd.read_csv(EVENT_AUDIT_DIR / "scenarios_summary.csv").set_index("scenario")
    assert summary.index.is_unique
    baseline = {}
    supply_duplicates = []
    critical_unreported = 0

    for spec in specs:
        scen_id = scenario_name(spec["flood"], spec["seed"], spec["offset_m"], spec["delay_profile"])
        in_dir = GAMA_INPUTS_DIR / scen_id
        sync_dir = GAMA_INCLUDES_DIR / scen_id
        audit_path = EVENT_AUDIT_DIR / f"{scen_id}.csv"
        assert audit_path.exists()

        # The private environment link table is separate from both public streams.
        for fname in ("households.csv", "incidents.csv", "report_links.csv", "crowd_events_ml.csv", "crowd_events_oracle.csv"):
            assert (in_dir / fname).exists() and (sync_dir / fname).exists()
            assert (in_dir / fname).read_bytes() == (sync_dir / fname).read_bytes()

        hh = pd.read_csv(in_dir / "households.csv")
        inc = pd.read_csv(in_dir / "incidents.csv")
        ml = pd.read_csv(in_dir / "crowd_events_ml.csv")
        oracle = pd.read_csv(in_dir / "crowd_events_oracle.csv")
        audit = pd.read_csv(audit_path)
        links = pd.read_csv(in_dir / "report_links.csv", keep_default_na=False)
        assert list(links.columns) == REPORT_LINK_COLUMNS
        assert links["report_id"].is_unique
        expected = audit.loc[audit["observed_minute"] >= 0, REPORT_LINK_COLUMNS].fillna("")
        pd.testing.assert_frame_equal(links, expected.reset_index(drop=True))

        # Exact schemas & no data leakage into ML / Oracle streams
        assert list(ml.columns) == CROWD_EVENT_COLUMNS
        assert list(oracle.columns) == CROWD_EVENT_COLUMNS
        assert list(audit.columns) == EVENT_AUDIT_COLUMNS
        assert len(audit) == CANDIDATE_REPORTS_PER_SCENARIO == 360
        assert audit["report_id"].is_unique and audit["source_msg_id"].is_unique
        source = predictions.loc[audit["source_msg_id"]]
        for column in ("true_label", "true_priority", "pred_label", "pred_priority"):
            assert audit[column].tolist() == source[column].tolist()
        np.testing.assert_allclose(audit["confidence"], source["confidence"], rtol=0, atol=1e-6)
        # A block of sequential IDs must not reveal the original service.
        ordered = audit.sort_values("report_id")["true_label"]
        assert ordered.ne(ordered.shift()).sum() > len(LABEL_NAMES)
        fixed = ["source_msg_id", "target_id", "true_priority", "pred_label", "is_duplicate"]
        key = (spec["flood"], spec["seed"])
        current = audit.set_index("report_id")[fixed].sort_index()
        pd.testing.assert_frame_equal(baseline.setdefault(key, current), current)
        if spec["offset_m"] == 0 and spec["delay_profile"] == "base":
            dups = audit.loc[(audit["true_label"] == "deliver_supply") & (audit["is_duplicate"] == 1)]
            supply_duplicates.append(predictions.loc[dups["source_msg_id"]])
        assert "incident_id" not in ml.columns and "true_label" not in ml.columns
        assert "incident_id" not in oracle.columns

        # No irrelevant rows in ML or Oracle streams
        assert set(ml["service_type"]).issubset(set(SERVICE_LABELS))
        assert set(oracle["service_type"]).issubset(set(SERVICE_LABELS))
        assert (oracle["confidence"] == 1.0).all()

        # Chronological sorting by received_minute
        assert ml["received_minute"].is_monotonic_increasing
        assert oracle["received_minute"].is_monotonic_increasing

        # Exact stream membership match with audit table
        ml_aud = audit[audit["in_ml_stream"] == 1].set_index("report_id")
        or_aud = audit[audit["in_oracle_stream"] == 1].set_index("report_id")
        assert set(ml["report_id"]) == set(ml_aud.index)
        assert set(oracle["report_id"]) == set(or_aud.index)
        assert ml["service_type"].tolist() == ml_aud.loc[ml["report_id"], "pred_label"].tolist()
        assert ml["triage_tier"].tolist() == ml_aud.loc[ml["report_id"], "pred_priority"].tolist()

        # Oracle contains ZERO false alarms and ZERO misclassifications
        assert (or_aud["true_label"] != "irrelevant").all()
        assert (or_aud["incident_id"].fillna("") != "").all()
        for r in oracle.itertuples():
            ar = or_aud.loc[r.report_id]
            assert r.service_type == ar["true_label"]
            assert int(r.triage_tier) == int(ar["true_priority"])

        # Shared reports between ML and Oracle have identical observed/received minutes & target
        shared_ids = set(ml["report_id"]) & set(oracle["report_id"])
        ml_idx = ml.set_index("report_id")
        or_idx = oracle.set_index("report_id")
        for rid in shared_ids:
            assert int(ml_idx.loc[rid, "observed_minute"]) == int(or_idx.loc[rid, "observed_minute"])
            assert int(ml_idx.loc[rid, "received_minute"]) == int(or_idx.loc[rid, "received_minute"])
            assert ml_idx.loc[rid, "target_id"] == or_idx.loc[rid, "target_id"]

        # Strict causal ordering: onset <= observed <= received, delay bounds for in-window primaries
        d_min, d_max = CROWD_DELAY_PROFILES_MIN[spec["delay_profile"]]
        matched = audit[audit["incident_id"].fillna("") != ""]
        reference = inc.set_index("incident_id").loc[matched["incident_id"]]
        assert reference["onset_minute"].tolist() == matched["onset_minute"].tolist()
        assert reference["pre_existing"].tolist() == matched["pre_existing"].tolist()
        assert reference["true_priority"].tolist() == matched["true_priority"].tolist()
        assert reference["service_type"].tolist() == matched["true_label"].tolist()
        assert reference["target_id"].tolist() == matched["target_id"].tolist()
        assert (matched["observed_minute"].to_numpy() <= reference["end_minute"].to_numpy()).all()
        primaries = matched[matched["is_duplicate"] == 0]
        initial = primaries[primaries.reportable_minute.eq(0)]
        urgent = initial[initial.true_priority.eq(3)]
        assert urgent.observed_minute.between(0, INITIAL_URGENT_OBSERVATION_WINDOW_MIN).all()
        assert (initial.received_minute - initial.observed_minute).between(d_min, d_max).all()
        if spec["flood"] == "nov2023" and spec["delay_profile"] == "base":
            assert urgent.received_minute.gt(d_max).any()
            assert ((urgent.received_minute - 1) // 15).nunique() >= 3
        assert primaries["incident_id"].is_unique
        assert set(primaries["incident_id"]) == set(matched["incident_id"])
        critical = set(inc.loc[inc["is_critical_road"] == 1, "incident_id"])
        covered = critical.intersection(matched["incident_id"])
        assert summary.loc[scen_id, "critical_roads_with_candidate_reports"] == len(covered)
        critical_unreported += len(critical - covered)
        assert (matched["onset_minute"] >= 0).all()
        assert (matched["onset_minute"] <= matched["observed_minute"]).all()
        assert (matched["observed_minute"] <= matched["received_minute"]).all()

        assert (matched["onset_minute"] <= matched["reportable_minute"]).all()
        assert (matched["reportable_minute"] <= matched["observed_minute"]).all()
        # All services keep their original clock except ordinary SOS at a home
        # with an upper floor. Check against the scenario curve, including offsets.
        sos = matched[matched.true_label.eq("help_shelter")].merge(
            hh, left_on="target_id", right_on="household_id", validate="many_to_one",
        )
        upper = sos[sos.vulnerable.eq(0) & sos.has_upper_refuge.eq(1)]
        others = matched[~matched.report_id.isin(upper.report_id)]
        assert others.onset_minute.equals(others.reportable_minute)
        if not upper.empty:
            curve = pd.read_csv(GAMA_INCLUDES_DIR / f"flood_curve_{spec['flood']}.csv")
            stage = curve.water_level_m.to_numpy() + spec["offset_m"]
            for row in upper.itertuples():
                assert stage[row.observed_minute] >= row.refuge_floor_elev_m
                assert stage[row.reportable_minute] >= row.refuge_floor_elev_m
                assert (stage[row.onset_minute:row.reportable_minute] < row.refuge_floor_elev_m).all()
        noise = audit[audit.true_label.eq("irrelevant")]
        assert noise.incident_id.isna().all()
        assert noise.reportable_minute.eq(-1).all()
        assert set(noise.report_id).isdisjoint(or_aud.index)
        if spec["offset_m"] == 0:
            assert len(sos[~sos.is_duplicate.astype(bool)]) == 37
        in_win_prim = matched[(matched["reportable_minute"] > 0) & (matched["is_duplicate"] == 0)]
        if not in_win_prim.empty:
            delays = in_win_prim["received_minute"] - in_win_prim["reportable_minute"]
            assert (delays >= d_min).all() and (delays <= d_max).all()

        # Vulnerable households NEVER self-report
        vuln_ids = set(hh.loc[hh["vulnerable"] == 1, "household_id"])
        vuln_reports = matched[matched["target_id"].isin(vuln_ids)]
        if not vuln_reports.empty:
            assert (vuln_reports["report_source"] == "neighbor_for_vulnerable").all()
            witnesses = hh[hh.vulnerable.eq(0)]
            for home in hh[hh.household_id.isin(vuln_reports.target_id)].itertuples():
                distances = np.hypot(witnesses.home_x - home.home_x, witnesses.home_y - home.home_y)
                assert distances.min() <= VULNERABLE_NEIGHBOR_REPORT_RADIUS_M

        # Unreported incidents & offline-preserved hotspot duplicates both exist
        reported_inc = set(matched["incident_id"])
        assert len(set(inc["incident_id"]) - reported_inc) > 0
        assert int((matched["is_duplicate"] == 1).sum()) > 0
        # Confirm ML stream retains raw duplicates (NOT statically deduplicated offline)
        ml_dup_targets = ml.groupby(["target_id", "service_type"]).size()
        assert (ml_dup_targets >= 2).any(), f"Expected raw hotspot duplicates in {scen_id} crowd_events_ml.csv"

    # Road weighting must allow zero reports. Both supply tiers can have duplicate reports.
    assert critical_unreported > 0
    assert (summary["critical_roads_with_candidate_reports"] == 0).any()
    duplicate_sources = pd.concat(supply_duplicates)
    assert set(duplicate_sources["true_priority"]) == {2, 3}
    assert duplicate_sources["genre"].nunique() > 1

    # Explicit unit test for online Matchmaker dedup contract (Plan Section 6):
    # - Same target_id + same service_type within 60 m & 15 min -> merged, max confidence forward
    # - Two DIFFERENT households 10 m apart with same service_type & time -> NEVER merged!
    # - Same target_id separated by 16 min (> 15 min) -> NEVER merged!
    synth_events = pd.DataFrame(
        [
            {"report_id": "R1", "observed_minute": 100, "received_minute": 110, "service_type": "help_shelter", "triage_tier": 3, "confidence": 0.72, "target_id": "HH_0001", "target_x": 776000.0, "target_y": 1823000.0, "subzone": "con_hen"},
            {"report_id": "R2", "observed_minute": 105, "received_minute": 120, "service_type": "help_shelter", "triage_tier": 3, "confidence": 0.91, "target_id": "HH_0001", "target_x": 776000.0, "target_y": 1823000.0, "subzone": "con_hen"},
            {"report_id": "R3", "observed_minute": 106, "received_minute": 120, "service_type": "help_shelter", "triage_tier": 3, "confidence": 0.85, "target_id": "HH_0002", "target_x": 776010.0, "target_y": 1823000.0, "subzone": "con_hen"},
            {"report_id": "R4", "observed_minute": 130, "received_minute": 140, "service_type": "help_shelter", "triage_tier": 3, "confidence": 0.80, "target_id": "HH_0001", "target_x": 776000.0, "target_y": 1823000.0, "subzone": "con_hen"},
        ]
    )
    deduped, n_merged = simulate_online_matchmaker_dedup(synth_events, radius_m=60.0, window_min=15)
    assert n_merged == 1
    assert len(deduped) == 3
    first_hh1 = next(d for d in deduped if d["first_report_id"] == "R1")
    assert first_hh1["merged_report_ids"] == ["R1", "R2"]
    assert math.isclose(first_hh1["confidence"], 0.91, abs_tol=1e-9)
    assert any(d["target_id"] == "HH_0002" for d in deduped)
    assert any(d["first_report_id"] == "R4" for d in deduped)
