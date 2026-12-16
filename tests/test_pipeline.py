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
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely as sh
from pyproj import CRS, Transformer
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin, rowcol
from scipy.ndimage import binary_propagation
from shapely.geometry import Point, box
from shapely.ops import unary_union

from src.config import (
    ARCHIVE_HANOI_GIS_DIR,
    BBOX_WGS84,
    BUILDING_CLUSTER_ELEV_SPLIT_M,
    BUILDINGS_FOOTPRINTS_PATH,
    CLEAN_DATASET_PATH,
    CON_HEN_MIN_CLUSTERS_WARN,
    CRS_UTM,
    CRS_WGS84,
    DEM_CELLSIZE_M,
    DEM_RAW_BACKUP_PATH,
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
    KIM_LONG_KNOTS,
    LABEL_NAMES,
    LABEL_TO_ID,
    MAX_ISLAND_RIVER_OVERLAP_M2,
    MIN_BUILDING_AREA_M2,
    NUM_CRITICAL_ROADS,
    NUM_RESCUE_CENTERS,
    OFFICIAL_BULLETIN_COLUMNS,
    OFFICIAL_BULLETINS_PATHS,
    PREPROCESS_STATS_PATH,
    PROJECT_ROOT,
    RAW_CATEGORIES_PATH,
    RAW_DATA_DIR,
    RAW_MESSAGES_PATH,
    RESCUE_CENTER_CAPACITY_MAX,
    RESCUE_CENTER_CAPACITY_MIN,
    RIVER_CARVE_MAX_ELEV_M,
    ROAD_PASS_LEVEL_RULES_M,
    SIM_START_HOUR_VN,
    SIM_TOTAL_MINUTES,
    SUBZONES,
    TEST_PATH,
    TEST_RATIO,
    TRAIN_PATH,
    TRAIN_RATIO,
    VAL_PATH,
    VAL_RATIO,
    VN_ZEROSHOT_MAX_WELL_MEANING_IRRELEVANT,
    VN_ZEROSHOT_MIN_WELL_MEANING_IRRELEVANT,
    VN_ZEROSHOT_PATH,
    VN_ZEROSHOT_PER_CLASS,
    VN_ZEROSHOT_TOTAL,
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
