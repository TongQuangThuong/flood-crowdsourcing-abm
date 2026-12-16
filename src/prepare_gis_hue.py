"""Build standardized EPSG:32648 GIS layers, FABDEM V1-2 DEM, flood curves, and
official bulletins for central Hue City (Plan V2.1, Phase 1).

Study area:
  Central downstream Perfume River (Song Huong), Hue City, Vietnam
  WGS84 bbox: 16.4600-16.4900 N, 107.5760-107.6060 E (~3.20 x 3.32 km, EPSG:32648)
  Northern bound (16.4900 N) fully encloses Con Hen island (north tip ~16.48868 N).

Data sources & licenses:
  - Roads, water bodies, Citadel boundary, rescue centers, OSM building attributes:
    OpenStreetMap contributors (ODbL 1.0)
  - Building footprints: Microsoft Global ML Building Footprints (CDLA-Permissive-2.0)
  - Bare-earth terrain: FABDEM V1-2 (Hawker et al. 2022, University of Bristol,
    CC BY-NC-SA 4.0)

Outputs:
  gama_project/includes/:
    - river.shp (+ dbf/shx/prj/cpg)
    - roads.shp
    - buildings.shp
    - rescue_centers.shp
    - dem.asc + dem.prj (WKT1_ESRI)
    - gis_metadata.json
    - flood_curve_oct2025.csv, flood_curve_nov2023.csv (synced from data/gama_inputs/)
    - official_bulletins_oct2025.csv, official_bulletins_nov2023.csv (synced)
  data/processed/:
    - buildings_footprints_hue.csv (filtered footprints -> 50 m cluster bld_id link)
    - dem_fabdem_raw_25m.asc (+ .prj) (uncarved FABDEM 25 m reference grid)
  data/gama_inputs/:
    - flood_curve_oct2025.csv, flood_curve_nov2023.csv
    - official_bulletins_oct2025.csv, official_bulletins_nov2023.csv
  results/figures/:
    - gis_00_hue_study_area_overview.png
"""

from __future__ import annotations

import csv
import gzip
import heapq
import io
import json
import math
import shutil
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.font_manager import get_font_names
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely as sh
from pyproj import CRS, Geod, Transformer
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.interpolate import PchipInterpolator
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    shape,
)
from shapely.ops import linemerge, nearest_points, polygonize, unary_union

from src.config import (
    ALLOWED_HIGHWAYS,
    BBOX_WGS84,
    BUILDING_CLUSTER_CELL_M,
    BUILDING_CLUSTER_ELEV_SPLIT_M,
    BUILDING_SIMPLIFY_TOL_M,
    BUILDINGS_FOOTPRINTS_PATH,
    CON_HEN_MIN_CLUSTERS_WARN,
    CRS_UTM,
    CRS_WGS84,
    DEM_CELLSIZE_M,
    DEM_NODATA,
    DEM_RAW_BACKUP_PATH,
    FLOOD_CURVE_PATHS,
    FLOOD_SCENARIOS,
    GAMA_INCLUDES_DIR,
    GIS_BUILDINGS_PATH,
    GIS_CACHE_DIR,
    GIS_DEM_PATH,
    GIS_DEM_PRJ_PATH,
    GIS_METADATA_PATH,
    GIS_OVERVIEW_FIGURE_PATH,
    GIS_RESCUE_CENTERS_PATH,
    GIS_RIVER_PATH,
    GIS_ROADS_PATH,
    KIM_LONG_ALARM_LEVELS_M,
    KIM_LONG_KNOTS,
    MAX_BUILDING_RIVER_OVERLAP_RATIO,
    MAX_BUILDING_ROAD_DIST_M,
    MAX_ISLAND_RIVER_OVERLAP_M2,
    MIN_BUILDING_AREA_M2,
    MIN_WATER_BODY_AREA_M2,
    NUM_CRITICAL_ROADS,
    NUM_RESCUE_CENTERS,
    OFFICIAL_BULLETIN_COLUMNS,
    OFFICIAL_BULLETINS_PATHS,
    OSM_IDS_HUE,
    RESCUE_CENTER_CAPACITY_MAX,
    RESCUE_CENTER_CAPACITY_MIN,
    RIVER_CARVE_MAX_ELEV_M,
    ROAD_MAX_MERGE_LEN_M,
    ROAD_PASS_LEVEL_RULES_M,
    ROAD_QUERY_BUFFER_DEG,
    SIM_START_HOUR_VN,
    SIM_TOTAL_MINUTES,
    SUBZONES,
    ensure_directories,
)

HTTP_HEADERS = {
    "User-Agent": "HueFloodCrowdsourcingABM/2.1 (DATN TLU; academic research)"
}

FABDEM_TILE_URL = (
    "https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/"
    "N10E100-N20E110_FABDEM_V1-2/N16E107_FABDEM_V1-2.tif"
)
MS_CATALOG_URLS = (
    "https://bfppub.blob.core.windows.net/$web/2026-11-12/dataset-links.csv",
    "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv",
)
MS_QUADKEYS = ("132213000", "132213001")

# Six real OSM public facilities across both riverbanks (3 North bank, 3 South bank).
# Simulated shelter points for scenario modeling — NOT an official municipal evacuation roster.
RESCUE_CENTER_SPECS: list[dict[str, Any]] = [
    {
        "rc_id": 1,
        "osm_way_id": 531031515,
        "name": "Trường Tiểu học Trần Quốc Toản",
        "address_post_2025": "10 Lâm Mộng Quang, Phường Phú Xuân, TP. Huế",
        "subzone": "citadel_high",
        "src_type": "school",
        "capacity": 240,
        "bank": "north",
        "floor_note": "Trường học nhiều tầng trong Kinh thành gần cửa Đông Ba; nền ~5,53 m khô hoàn toàn ở mọi mốc.",
        "rationale": "Vị trí thật trên OSM bờ Bắc (Phường Phú Xuân) gần chợ Đông Ba/Trần Hưng Đạo, kết nối trực tiếp trục đường chính.",
    },
    {
        "rc_id": 2,
        "osm_way_id": 695810726,
        "name": "Trường THCS Thống Nhất",
        "address_post_2025": "21/35 Đặng Dung, Phường Phú Xuân, TP. Huế",
        "subzone": "citadel_high",
        "src_type": "school",
        "capacity": 240,
        "bank": "north",
        "floor_note": "Khuôn viên trường học nhiều tầng (4.071 m²) phía Đông Kinh thành; nền ~5,43 m khô hoàn toàn ở mọi mốc.",
        "rationale": "Vị trí thật trên OSM bờ Bắc (Phường Phú Xuân) trong vùng cao Kinh thành, điểm tiếp nhận gần nhất cho hướng di dời từ Gia Hội (~1,19 km) và Đông Ba.",
    },
    {
        "rc_id": 3,
        "osm_way_id": 1409730893,
        "name": "Trường THPT Nguyễn Huệ",
        "address_post_2025": "83 Đinh Tiên Hoàng, Phường Phú Xuân, TP. Huế",
        "subzone": "citadel_high",
        "src_type": "school",
        "capacity": 240,
        "bank": "north",
        "floor_note": "Trường THPT công lập khuôn viên rộng (~14.048 m²) nhiều dãy nhà cao tầng; nền khô tới ~4,58 m (qua đỉnh 2023), tầng trên an toàn ở đỉnh 5,05 m.",
        "rationale": "Trường công lập lớn trên OSM bờ Bắc (Phường Phú Xuân), cách RC2 ~350 m và cách trung tâm Gia Hội ~1,44 km; làm điểm tiếp nhận dự phòng nối tiếp cho bờ Bắc.",
    },
    {
        "rc_id": 4,
        "osm_way_id": 695770476,
        "name": "UBND Thành phố Huế",
        "address_post_2025": "16 Lê Lợi, Phường Thuận Hóa, TP. Huế",
        "subzone": "phu_hoi_vy_da",
        "src_type": "townhall",
        "capacity": 240,
        "bank": "south",
        "floor_note": "Công sở 4 tầng trên OSM (building:levels=4) trục Lê Lợi; nền ~6,37 m khô hoàn toàn ở mọi mốc.",
        "rationale": "Trụ sở công cộng trọng điểm bờ Nam (Phường Thuận Hóa) có thông tin số tầng trực tiếp từ OSM và cao trình vượt xa đỉnh lũ.",
    },
    {
        "rc_id": 5,
        "osm_way_id": 1033691531,
        "name": "Trường ĐH Sư phạm - ĐH Huế",
        "address_post_2025": "34 Lê Lợi, Phường Thuận Hóa, TP. Huế",
        "subzone": "phu_hoi_vy_da",
        "src_type": "university",
        "capacity": 300,
        "bank": "south",
        "floor_note": "Khuôn viên đại học nhiều tòa nhà cao tầng trên đường Lê Lợi (~37.700 m²); nền ~5,48 m khô hoàn toàn ở mọi mốc.",
        "rationale": "Vị trí thật trên OSM bờ Nam (Phường Thuận Hóa) sát khu vực Đập Đá – Nguyễn Công Trứ – Phú Hội, đường tiếp cận trục lớn.",
    },
    {
        "rc_id": 6,
        "osm_way_id": 1570130361,
        "name": "Trường THPT Nguyễn Trường Tộ",
        "address_post_2025": "3 Nguyễn Tri Phương, Phường Thuận Hóa, TP. Huế",
        "subzone": "phu_hoi_vy_da",
        "src_type": "school",
        "capacity": 240,
        "bank": "south",
        "floor_note": "Trường THPT công lập nhiều tầng trung tâm khu vực Phú Hội; nền đất khô tới ~4,76 m (qua đỉnh 2023), tầng trên an toàn ở đỉnh 5,05 m.",
        "rationale": "Trường THPT công lập bờ Nam (Phường Thuận Hóa) nằm giữa cụm Phú Hội – Nguyễn Công Trứ, giảm quãng đường sơ tán nội khu.",
    },
]

# High major bridges crossing Perfume River / Dong Ba / Nhu Y assumed passable >= 6.50 m
HIGH_BRIDGE_NAME_KEYWORDS: tuple[str, ...] = (
    "trường tiền",
    "phu xuan",
    "phú xuân",
    "gia hội",
    "đông ba",
    "vĩ dạ",
    "vỹ dạ",
)


# ------------------------------------------------------------------------------
# Projection & geometry helpers
# ------------------------------------------------------------------------------


def _make_transformers() -> tuple[Transformer, Transformer]:
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
    to_wgs = Transformer.from_crs(CRS_UTM, CRS_WGS84, always_xy=True)
    return to_utm, to_wgs


def _project_geom(geom: sh.Geometry, transformer: Transformer) -> sh.Geometry:
    return sh.transform(geom, lambda pts: np.column_stack(transformer.transform(*pts.T)))


def _extract_polygons(geom: sh.Geometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for part in geom.geoms:
            out.extend(_extract_polygons(part))
        return out
    return []


def _extract_linestrings(geom: sh.Geometry) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, (MultiLineString, GeometryCollection)):
        out: list[LineString] = []
        for part in geom.geoms:
            out.extend(_extract_linestrings(part))
        return out
    return []


def _largest_polygon(geom: sh.Geometry) -> Polygon:
    polys = _extract_polygons(geom)
    if not polys:
        raise ValueError("Expected at least one polygon")
    return max(polys, key=lambda p: p.area)


def _multipolygon_from_osm_relation(
    rel: dict[str, Any],
    ways: dict[int, dict[str, Any]],
    nodes: dict[int, tuple[float, float]],
) -> sh.Geometry:
    outer_lines: list[LineString] = []
    inner_lines: list[LineString] = []
    for member in rel.get("members", []):
        if member.get("type") != "way":
            continue
        ref = member.get("ref")
        if ref not in ways:
            continue
        nds = [k for k in ways[ref].get("nodes", []) if k in nodes]
        if len(nds) < 2:
            continue
        line = LineString([nodes[k] for k in nds])
        role = member.get("role", "outer")
        if role == "inner":
            inner_lines.append(line)
        else:
            outer_lines.append(line)
    outer_polys = list(polygonize(outer_lines))
    if not outer_polys:
        return Polygon()
    outer_union = unary_union(outer_polys)
    if inner_lines:
        inner_polys = list(polygonize(inner_lines))
        if inner_polys:
            outer_union = outer_union.difference(unary_union(inner_polys))
    return sh.make_valid(outer_union)


# ------------------------------------------------------------------------------
# Raw cache management (auto-downloads if cache missing)
# ------------------------------------------------------------------------------


def _geom_intersects_bbox(geom: dict[str, Any], w: float, s: float, e: float, n: float) -> bool:
    coords = geom.get("coordinates")
    if not coords:
        return False
    gtype = geom.get("type")
    if gtype == "Polygon":
        rings = [coords[0]]
    elif gtype == "MultiPolygon":
        rings = [p[0] for p in coords]
    else:
        return False
    xs = [pt[0] for ring in rings for pt in ring]
    ys = [pt[1] for ring in rings for pt in ring]
    if not xs:
        return False
    return not (max(xs) < w or min(xs) > e or max(ys) < s or min(ys) > n)


def ensure_raw_caches() -> dict[str, Path]:
    """Ensure OSM buffered map, river relations, Microsoft buildings, and FABDEM exist."""
    ensure_directories()

    osm_path = GIS_CACHE_DIR / "hue_osm_buffered.json.gz"
    if not osm_path.exists():
        s = BBOX_WGS84["lat_min"] - ROAD_QUERY_BUFFER_DEG
        n = BBOX_WGS84["lat_max"] + ROAD_QUERY_BUFFER_DEG
        w = BBOX_WGS84["lon_min"] - ROAD_QUERY_BUFFER_DEG
        e = BBOX_WGS84["lon_max"] + ROAD_QUERY_BUFFER_DEG
        url = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={w:.4f},{s:.4f},{e:.4f},{n:.4f}"
        print(f"  [OSM] Downloading buffered map from {url} ...")
        r = requests.get(url, headers=HTTP_HEADERS, timeout=120)
        if r.status_code == 200:
            data = r.json()
        else:
            mid_lat = round((s + n) / 2.0, 4)
            merged: dict[tuple[str, int], dict[str, Any]] = {}
            for s0, n0 in ((s, mid_lat), (mid_lat, n)):
                sub = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={w:.4f},{s0:.4f},{e:.4f},{n0:.4f}"
                sr = requests.get(sub, headers=HTTP_HEADERS, timeout=120)
                sr.raise_for_status()
                for el in sr.json().get("elements", []):
                    merged[(el["type"], el["id"])] = el
            data = {"elements": list(merged.values())}
        with gzip.open(osm_path, "wt", encoding="utf-8") as f:
            json.dump(data, f)

    rel_paths: dict[int, Path] = {}
    for rel_id in (OSM_IDS_HUE["song_huong_rel"], OSM_IDS_HUE["song_dong_ba_rel"]):
        rp = GIS_CACHE_DIR / f"song_{rel_id}.json.gz"
        if not rp.exists():
            url = f"https://api.openstreetmap.org/api/0.6/relation/{rel_id}/full.json"
            print(f"  [OSM] Downloading relation/{rel_id} ...")
            r = requests.get(url, headers=HTTP_HEADERS, timeout=120)
            r.raise_for_status()
            with gzip.open(rp, "wt", encoding="utf-8") as f:
                json.dump(r.json(), f)
        rel_paths[rel_id] = rp

    ms_meta_path = GIS_CACHE_DIR / "ms_catalog_meta.json"
    ms_paths = {qk: GIS_CACHE_DIR / f"hue_ms_{qk}.jsonl.gz" for qk in MS_QUADKEYS}
    if not (all(p.exists() for p in ms_paths.values()) and ms_meta_path.exists()):
        catalog_text = None
        used_url = None
        for cu in MS_CATALOG_URLS:
            try:
                r = requests.get(cu, headers=HTTP_HEADERS, timeout=90)
                if r.status_code == 200 and "QuadKey" in r.text[:200]:
                    catalog_text = r.text
                    used_url = cu
                    break
            except Exception:
                continue
        if catalog_text is None:
            raise RuntimeError("Failed to download Microsoft building footprints catalog")
        urls_by_qk: dict[str, str] = {}
        for row in csv.DictReader(io.StringIO(catalog_text)):
            if (row.get("Location") or "").strip().lower() == "vietnam":
                qk = (row.get("QuadKey") or "").strip()
                if qk in MS_QUADKEYS:
                    urls_by_qk[qk] = row["Url"].strip()
        fw = BBOX_WGS84["lon_min"] - 0.001
        fs = BBOX_WGS84["lat_min"] - 0.001
        fe = BBOX_WGS84["lon_max"] + 0.001
        fn = BBOX_WGS84["lat_max"] + 0.001
        counts: dict[str, int] = {}
        for qk, url in urls_by_qk.items():
            out_p = ms_paths[qk]
            kept = 0
            with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                resp.raw.decode_content = False
                with gzip.GzipFile(fileobj=resp.raw) as gz_in, gzip.open(
                    out_p, "wt", encoding="utf-8"
                ) as gz_out:
                    for raw_line in gz_in:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if _geom_intersects_bbox(obj.get("geometry", {}), fw, fs, fe, fn):
                            gz_out.write(line + "\n")
                            kept += 1
            counts[qk] = kept
        ms_meta_path.write_text(
            json.dumps(
                {
                    "catalog_url": used_url,
                    "quadkey_urls": urls_by_qk,
                    "filtered_bbox_wgs84": [fw, fs, fe, fn],
                    "kept_counts": counts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    fabdem_path = GIS_CACHE_DIR / "N16E107_FABDEM_V1-2.tif"
    if not fabdem_path.exists():
        print(f"  [FABDEM] Downloading {FABDEM_TILE_URL} ...")
        r = requests.get(FABDEM_TILE_URL, headers=HTTP_HEADERS, stream=True, timeout=180)
        r.raise_for_status()
        tmp = fabdem_path.with_suffix(".tif.tmp")
        with tmp.open("wb") as f:
            shutil.copyfileobj(r.raw, f)
        tmp.rename(fabdem_path)

    return {
        "osm": osm_path,
        "song_huong": rel_paths[OSM_IDS_HUE["song_huong_rel"]],
        "song_dong_ba": rel_paths[OSM_IDS_HUE["song_dong_ba_rel"]],
        "ms_132213000": ms_paths["132213000"],
        "ms_132213001": ms_paths["132213001"],
        "ms_meta": ms_meta_path,
        "fabdem": fabdem_path,
    }


def _load_osm_gz(
    path: Path,
) -> tuple[dict[int, tuple[float, float]], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        elements = json.load(f)["elements"]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    ways = {e["id"]: e for e in elements if e["type"] == "way"}
    rels = {e["id"]: e for e in elements if e["type"] == "relation"}
    return nodes, ways, rels


# ------------------------------------------------------------------------------
# 1. Grid extent & UTM bounds
# ------------------------------------------------------------------------------


def compute_utm_grid_bounds(
    to_utm: Transformer,
) -> tuple[Polygon, Polygon, tuple[float, float, float, float], int, int]:
    """Project WGS84 study bbox to EPSG:32648 and snap outward to 25 m grid."""
    wgs_win = box(
        BBOX_WGS84["lon_min"],
        BBOX_WGS84["lat_min"],
        BBOX_WGS84["lon_max"],
        BBOX_WGS84["lat_max"],
    )
    wgs_win_utm = _project_geom(wgs_win, to_utm)
    bxmin, bymin, bxmax, bymax = wgs_win_utm.bounds
    cs = DEM_CELLSIZE_M
    xmin = math.floor(bxmin / cs) * cs
    ymin = math.floor(bymin / cs) * cs
    xmax = math.ceil(bxmax / cs) * cs
    ymax = math.ceil(bymax / cs) * cs
    ncols = int(round((xmax - xmin) / cs))
    nrows = int(round((ymax - ymin) / cs))
    clip_box = box(xmin, ymin, xmax, ymax)
    return wgs_win_utm, clip_box, (xmin, ymin, xmax, ymax), ncols, nrows


# ------------------------------------------------------------------------------
# 2. Water bodies & subzone partitions
# ------------------------------------------------------------------------------


def build_water_and_subzones(
    caches: dict[str, Path],
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, dict[str, Any]],
    rels: dict[int, dict[str, Any]],
    clip_box: Polygon,
    wgs_win_utm: Polygon,
    to_utm: Transformer,
    to_wgs: Transformer,
) -> dict[str, Any]:
    """Build river.shp (connected rivers vs isolated water >= 5000 m2) and 4 subzones."""
    # Main connected river flood sources (outer - inner rings)
    ns_h, ws_h, rs_h = _load_osm_gz(caches["song_huong"])
    huong_full = _project_geom(
        _multipolygon_from_osm_relation(rs_h[OSM_IDS_HUE["song_huong_rel"]], ws_h, ns_h),
        to_utm,
    )
    ns_db, ws_db, rs_db = _load_osm_gz(caches["song_dong_ba"])
    dongba_full = _project_geom(
        _multipolygon_from_osm_relation(rs_db[OSM_IDS_HUE["song_dong_ba_rel"]], ws_db, ns_db),
        to_utm,
    )
    nhuy_way = ways[OSM_IDS_HUE["con_hen_south_branch_way"]]
    nhuy_full = sh.make_valid(
        _project_geom(Polygon([nodes[k] for k in nhuy_way["nodes"]]), to_utm)
    )

    # Con Hen island (way/52656963)
    conhen_wgs = Polygon([nodes[k] for k in ways[OSM_IDS_HUE["con_hen_island_way"]]["nodes"]])
    conhen_utm = sh.make_valid(_project_geom(conhen_wgs, to_utm))

    # Critical QC: Song Huong vs Con Hen island overlap < 1 m^2; island inside window
    island_huong_overlap_m2 = float(huong_full.intersection(conhen_utm).area)
    assert island_huong_overlap_m2 < MAX_ISLAND_RIVER_OVERLAP_M2, (
        f"Song Huong overlaps Con Hen island by {island_huong_overlap_m2:.2f} m2!"
    )
    assert conhen_utm.within(clip_box), "Con Hen island extends outside clipped UTM study box!"

    # Also build connected centerline for narrow segments of Dong Ba & Nhu Y (hydraulic continuity)
    river_centerlines: list[LineString] = []
    for wid, w in ways.items():
        t = w.get("tags", {})
        if t.get("waterway") == "river" and t.get("tunnel") != "yes":
            nm = (t.get("name") or "").lower()
            if any(k in nm for k in ("hương", "đông ba", "như ý")):
                nds = [k for k in w.get("nodes", []) if k in nodes]
                if len(nds) >= 2:
                    ls = _project_geom(LineString([nodes[k] for k in nds]), to_utm).intersection(
                        clip_box
                    )
                    if not ls.is_empty:
                        river_centerlines.extend(_extract_linestrings(ls))

    huong_clip = sh.make_valid(huong_full.intersection(clip_box))
    dongba_clip = sh.make_valid(dongba_full.intersection(clip_box).difference(huong_clip))
    nhuy_clip = sh.make_valid(nhuy_full.intersection(clip_box).difference(unary_union([huong_clip, dongba_clip])))

    connected_sources = [
        ("Sông Hương", "river", 1, huong_clip),
        ("Sông Đông Ba", "river", 1, dongba_clip),
        ("Sông Như Ý - Nhánh Nam Cồn Hến", "river", 1, nhuy_clip),
    ]
    connected_union = sh.make_valid(unary_union([g for _, _, _, g in connected_sources]))

    # Secondary water bodies (natural=water or waterway=riverbank, clipped area >= 5000 m2)
    # Explicitly distinguished from flood propagation sources (is_source=0)
    isolated_records: list[tuple[str, str, int, sh.Geometry]] = []
    seen_water_union = connected_union
    skip_rel_ids = {OSM_IDS_HUE["song_huong_rel"], OSM_IDS_HUE["song_dong_ba_rel"]}
    skip_way_ids = {OSM_IDS_HUE["con_hen_south_branch_way"]}

    # Relations first (e.g. Ho Thanh Hao, Ngu Ha, Ho Tinh Tam, Ho Noi Kim Thuy)
    for rid, r in sorted(rels.items()):
        if rid in skip_rel_ids:
            continue
        t = r.get("tags", {})
        if not (t.get("natural") == "water" or t.get("waterway") == "riverbank"):
            continue
        # Only use relations whose member ways are all present in buffered cache
        if any(m.get("type") == "way" and m.get("ref") not in ways for m in r.get("members", [])):
            continue
        poly_wgs = _multipolygon_from_osm_relation(r, ways, nodes)
        if poly_wgs.is_empty:
            continue
        poly_utm = sh.make_valid(_project_geom(poly_wgs, to_utm).intersection(clip_box))
        poly_clean = sh.make_valid(poly_utm.difference(seen_water_union))
        if poly_clean.area >= MIN_WATER_BODY_AREA_M2:
            name = str(t.get("name") or f"Mặt nước rời (rel/{rid})")
            wtype = "moat_canal" if t.get("water") in ("moat", "canal") or "hà" in name.lower() else "isolated"
            isolated_records.append((name, wtype, 0, poly_clean))
            seen_water_union = sh.make_valid(unary_union([seen_water_union, poly_clean]))

    # Closed ways (e.g., Ho Ngoai Kim Thuy moat segments, lakes >= 5000 m2)
    for wid, w in sorted(ways.items()):
        if wid in skip_way_ids:
            continue
        t = w.get("tags", {})
        if not (t.get("natural") == "water" or t.get("waterway") == "riverbank"):
            continue
        nds = w.get("nodes", [])
        if len(nds) < 4 or nds[0] != nds[-1] or not all(k in nodes for k in nds):
            continue
        poly_utm = sh.make_valid(_project_geom(Polygon([nodes[k] for k in nds]), to_utm).intersection(clip_box))
        poly_clean = sh.make_valid(poly_utm.difference(seen_water_union))
        if poly_clean.area >= MIN_WATER_BODY_AREA_M2:
            name = str(t.get("name") or f"Mặt nước rời (way/{wid})")
            wtype = "moat_canal" if t.get("water") == "moat" else "isolated"
            isolated_records.append((name, wtype, 0, poly_clean))
            seen_water_union = sh.make_valid(unary_union([seen_water_union, poly_clean]))

    water_rows = []
    water_geoms = []
    for idx, (name, wtype, is_source, geom) in enumerate(connected_sources + isolated_records, start=1):
        # Keep only polygon components to ensure valid shapefile Polygon/MultiPolygon type
        polys = [p for p in _extract_polygons(geom) if p.area >= 1.0]
        if not polys:
            continue
        clean_geom = unary_union(polys)
        water_rows.append(
            {
                "riv_id": idx,
                "name": name[:80],
                "water_type": wtype,
                "is_source": int(is_source),
                "area_m2": round(float(clean_geom.area), 1),
            }
        )
        water_geoms.append(clean_geom)

    river_gdf = gpd.GeoDataFrame(water_rows, geometry=water_geoms, crs=CRS_UTM)
    all_water_union = sh.make_valid(unary_union(water_geoms))

    # Build 4 mutually exclusive subzone polygons covering all land in clip_box:
    #   con_hen          : Con Hen island (way/52656963)
    #   phu_hoi_vy_da    : South bank of Song Huong (Dap Da, Nguyen Cong Tru, Phu Hoi, Vy Da)
    #   citadel_high     : Kinh Thanh Hue (rel/21657722) on North bank
    #   dong_ba_gia_hoi  : Remainder of North bank (Dong Ba market, Chuong Duong, Gia Hoi)
    land_after_huong = sorted(
        _extract_polygons(clip_box.difference(huong_full)),
        key=lambda g: -g.area,
    )
    south_bank = None
    north_bank = None
    for part in land_after_huong:
        if part.intersection(conhen_utm).area > 1000.0:
            continue
        lon, lat = to_wgs.transform(part.centroid.x, part.centroid.y)
        if part.area > 1e6:
            if lat < 16.475 and lon > 107.588:
                south_bank = part
            else:
                north_bank = part
    assert south_bank is not None and north_bank is not None, "Failed to separate North and South banks"

    citadel_rel = rels[21657722]  # Kinh thanh Hue
    citadel_poly = sh.make_valid(
        _project_geom(_multipolygon_from_osm_relation(citadel_rel, ways, nodes), to_utm)
        .intersection(north_bank)
    )
    dong_ba_gia_hoi_poly = sh.make_valid(north_bank.difference(citadel_poly))

    subzone_polys: dict[str, sh.Geometry] = {
        "con_hen": conhen_utm,
        "citadel_high": citadel_poly,
        "dong_ba_gia_hoi": dong_ba_gia_hoi_poly,
        "phu_hoi_vy_da": south_bank,
    }

    # Connected land blocks separated by ALL connected rivers (Song Huong + Dong Ba + Nhu Y)
    # Ensures building clustering NEVER merges across any river channel.
    land_blocks = [
        p
        for p in sorted(
            _extract_polygons(clip_box.difference(connected_union)),
            key=lambda g: -g.area,
        )
        if p.area >= 50.0
    ]

    geod = Geod(ellps="WGS84")
    wgs_box_geom = box(
        BBOX_WGS84["lon_min"],
        BBOX_WGS84["lat_min"],
        BBOX_WGS84["lon_max"],
        BBOX_WGS84["lat_max"],
    )
    area_km2 = abs(geod.geometry_area_perimeter(wgs_box_geom)[0]) / 1e6
    width_km = geod.inv(
        BBOX_WGS84["lon_min"],
        (BBOX_WGS84["lat_min"] + BBOX_WGS84["lat_max"]) / 2.0,
        BBOX_WGS84["lon_max"],
        (BBOX_WGS84["lat_min"] + BBOX_WGS84["lat_max"]) / 2.0,
    )[2] / 1000.0
    height_km = geod.inv(
        BBOX_WGS84["lon_min"],
        BBOX_WGS84["lat_min"],
        BBOX_WGS84["lon_min"],
        BBOX_WGS84["lat_max"],
    )[2] / 1000.0

    return {
        "river_gdf": river_gdf,
        "connected_river_union": connected_union,
        "all_water_union": all_water_union,
        "river_centerlines": river_centerlines,
        "con_hen_poly": conhen_utm,
        "con_hen_wgs_bounds": list(conhen_wgs.bounds),
        "island_huong_overlap_m2": island_huong_overlap_m2,
        "subzone_polys": subzone_polys,
        "land_blocks": land_blocks,
        "study_geod": {
            "width_km": round(width_km, 3),
            "height_km": round(height_km, 3),
            "area_km2": round(area_km2, 3),
        },
    }


def _assign_subzone(pt: Point, subzone_polys: dict[str, sh.Geometry]) -> str:
    for sz in SUBZONES:
        if subzone_polys[sz].covers(pt):
            return sz
    # Fallback to nearest subzone polygon (e.g., bridge midpoint over water)
    return min(SUBZONES, key=lambda sz: subzone_polys[sz].distance(pt))


def _assign_land_block(pt: Point, land_blocks: list[Polygon]) -> int:
    for idx, poly in enumerate(land_blocks):
        if poly.covers(pt):
            return idx
    return min(range(len(land_blocks)), key=lambda idx: land_blocks[idx].distance(pt))


# ------------------------------------------------------------------------------
# 3. FABDEM V1-2 DEM resampling, river-only carving, and 5-checkpoint extraction
# ------------------------------------------------------------------------------


def _write_esri_ascii_and_prj(
    grid: np.ndarray,
    bounds: tuple[float, float, float, float],
    asc_path: Path,
    prj_path: Path,
) -> None:
    xmin, ymin, _, _ = bounds
    nrows, ncols = grid.shape
    header = (
        f"ncols         {ncols}\n"
        f"nrows         {nrows}\n"
        f"xllcorner     {xmin:.1f}\n"
        f"yllcorner     {ymin:.1f}\n"
        f"cellsize      {DEM_CELLSIZE_M:.1f}\n"
        f"NODATA_value  {DEM_NODATA:.1f}\n"
    )
    with asc_path.open("w", encoding="ascii", newline="\n") as f:
        f.write(header)
        for row in grid:
            f.write(" ".join(f"{val:.3f}" for val in row) + "\n")
    wkt_esri = CRS.from_string(CRS_UTM).to_wkt("WKT1_ESRI")
    prj_path.write_text(wkt_esri, encoding="ascii")


def _sample_grid_value(
    grid: np.ndarray,
    transform: rasterio.Affine,
    x: float,
    y: float,
) -> float:
    nrows, ncols = grid.shape
    col_f, row_f = ~transform * (x, y)
    r = int(np.clip(math.floor(row_f), 0, nrows - 1))
    c = int(np.clip(math.floor(col_f), 0, ncols - 1))
    return float(grid[r, c])


def _flood_fill_8conn(
    dem: np.ndarray,
    source_mask: np.ndarray,
    water_level_m: float,
) -> np.ndarray:
    """8-connected hydraulic flood fill from connected river cells."""
    nrows, ncols = dem.shape
    flooded = np.zeros((nrows, ncols), dtype=bool)
    seeds = source_mask & (dem <= water_level_m)
    queue: deque[tuple[int, int]] = deque(zip(*np.where(seeds)))
    flooded[seeds] = True
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < nrows and 0 <= nc < ncols and not flooded[nr, nc]:
                    if dem[nr, nc] <= water_level_m:
                        flooded[nr, nc] = True
                        queue.append((nr, nc))
    return flooded


def connected_flood_levels(dem: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Lowest stage reaching each cell, equivalent to 8-neighbour fill at any H.

    Each path requires H at least as high as its highest cell. Propagate the
    cheapest such path from all river cells once, including for receding water.
    """
    if dem.shape != sources.shape or not sources.any() or not np.isfinite(dem).all():
        raise ValueError("Need a finite DEM and nonempty river sources on the same grid")
    reached = np.full(dem.shape, np.inf)
    reached[sources] = dem[sources]
    queue = [(dem[r, c], r, c) for r, c in zip(*np.where(sources))]
    heapq.heapify(queue)
    rows, cols = dem.shape
    while queue:
        stage, r, c = heapq.heappop(queue)
        if stage > reached[r, c]:
            continue
        for rr in range(max(0, r - 1), min(rows, r + 2)):
            for cc in range(max(0, c - 1), min(cols, c + 2)):
                next_stage = max(stage, dem[rr, cc])
                if next_stage < reached[rr, cc]:
                    reached[rr, cc] = next_stage
                    heapq.heappush(queue, (next_stage, rr, cc))
    return reached


def road_wet_levels(
    lines: gpd.GeoSeries, levels: np.ndarray, transform: rasterio.Affine
) -> np.ndarray:
    """First connected water along each road. A point contact at a corner is insufficient."""
    if transform.b or transform.d or transform.a <= 0 or transform.e >= 0:
        raise ValueError("Road sampling expects the north-up DEM grid")
    rows, cols = np.indices(levels.shape)
    left = transform.c + transform.a * cols.ravel()
    top = transform.f + transform.e * rows.ravel()
    cells = sh.box(left, top + transform.e, left + transform.a, top)
    road_idx, cell_idx = sh.STRtree(cells).query(lines.array, predicate="intersects")
    overlaps = sh.intersection(lines.array.take(road_idx), cells[cell_idx])
    crosses = sh.length(overlaps) > 0
    result = np.full(len(lines), np.inf)
    np.minimum.at(result, road_idx[crosses], levels.ravel()[cell_idx[crosses]])
    if not np.isfinite(result).all():
        raise ValueError("A road has no positive-length overlap with the flood grid")
    return result


def road_is_cut(stage_m: float, pass_lvl: float, wet_lvl: float, is_bridge: int) -> bool:
    """Same rule as preview.gaml. H already includes the scenario offset."""
    return stage_m > 0 and stage_m >= pass_lvl and (is_bridge == 1 or stage_m >= wet_lvl)


def build_dem_and_checkpoints(
    fabdem_path: Path,
    bounds: tuple[float, float, float, float],
    ncols: int,
    nrows: int,
    water_info: dict[str, Any],
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, dict[str, Any]],
    to_utm: Transformer,
    to_wgs: Transformer,
    oct2025_0830_level_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, dict[str, Any]]:
    """Resample FABDEM V1-2 bilinearly to 25 m, carve only connected river cells <= 0.50 m."""
    xmin, ymin, xmax, ymax = bounds
    dst_transform = from_origin(xmin, ymax, DEM_CELLSIZE_M, DEM_CELLSIZE_M)
    dem_raw = np.full((nrows, ncols), np.nan, dtype=np.float64)

    with rasterio.open(fabdem_path) as src:
        src_crs = src.crs
        src_nodata = src.nodata
        reproject(
            source=rasterio.band(src, 1),
            destination=dem_raw,
            src_transform=src.transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=dst_transform,
            dst_crs=CRS.from_string(CRS_UTM),
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        # Also extract raw ~30 m FABDEM checkpoint stats directly from source raster
        win_30m = src.window(
            BBOX_WGS84["lon_min"] - 0.002,
            BBOX_WGS84["lat_min"] - 0.002,
            BBOX_WGS84["lon_max"] + 0.002,
            BBOX_WGS84["lat_max"] + 0.002,
        ).round_offsets().round_lengths()
        z_30m = src.read(1, window=win_30m, masked=True)
        tr_30m = src.window_transform(win_30m)
        checkpoints_30m: dict[str, dict[str, Any]] = {}
        checkpoint_specs = [
            ("dap_da", OSM_IDS_HUE["dap_da_way"], "Đập Đá"),
            ("chuong_duong", OSM_IDS_HUE["chuong_duong_way"], "Đường Chương Dương"),
            ("cho_dong_ba", OSM_IDS_HUE["dong_ba_market_way"], "Chợ Đông Ba"),
            ("con_hen", OSM_IDS_HUE["con_hen_island_way"], "Cồn Hến"),
            ("nguyen_cong_tru", OSM_IDS_HUE["nguyen_cong_tru_way"], "Đường Nguyễn Công Trứ"),
        ]
        for key, wid, label in checkpoint_specs:
            coords = [nodes[k] for k in ways[wid]["nodes"] if k in nodes]
            g_wgs = Polygon(coords) if coords[0] == coords[-1] else LineString(coords)
            mask30 = geometry_mask(
                [g_wgs], out_shape=z_30m.shape, transform=tr_30m, invert=True, all_touched=True
            )
            vals30 = z_30m[mask30].compressed()
            c_wgs = g_wgs.centroid
            c_utm = _project_geom(c_wgs, to_utm)
            checkpoints_30m[key] = {
                "label": label,
                "osm_way_id": wid,
                "centroid_wgs84": [round(float(c_wgs.x), 6), round(float(c_wgs.y), 6)],
                "centroid_utm": [round(float(c_utm.x), 2), round(float(c_utm.y), 2)],
                "fabdem_30m_n": int(len(vals30)),
                "fabdem_30m_min_m": round(float(vals30.min()), 3),
                "fabdem_30m_p25_m": round(float(np.percentile(vals30, 25)), 3),
                "fabdem_30m_median_m": round(float(np.median(vals30)), 3),
                "fabdem_30m_max_m": round(float(vals30.max()), 3),
            }

    assert not np.isnan(dem_raw).any(), "NaN pixels found after FABDEM bilinear resampling!"

    # Connected river mask: polygon interiors + river centerlines (to maintain 8-conn channels
    # along narrow Dong Ba / Nhu Y reaches without lowering adjacent urban streets)
    poly_mask = rasterize(
        [(water_info["connected_river_union"], 1)],
        out_shape=(nrows, ncols),
        transform=dst_transform,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    cl_geoms = [
        ls.intersection(water_info["connected_river_union"].buffer(1.0))
        for ls in water_info["river_centerlines"]
    ]
    cl_geoms = [g for g in cl_geoms if not g.is_empty]
    cl_mask = (
        rasterize(
            [(g, 1) for g in cl_geoms],
            out_shape=(nrows, ncols),
            transform=dst_transform,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        if cl_geoms
        else np.zeros((nrows, ncols), dtype=bool)
    )
    river_carve_mask = poly_mask | cl_mask

    # Carve ONLY identified connected river cells down to <= 0.50 m; land cells 100% untouched!
    dem_final = dem_raw.copy()
    dem_final[river_carve_mask] = np.minimum(dem_final[river_carve_mask], RIVER_CARVE_MAX_ELEV_M)
    assert np.array_equal(dem_final[~river_carve_mask], dem_raw[~river_carve_mask])
    # Match the exact three-decimal DEM read by GAMA and the phase 2 incident builder.
    dem_final = dem_final.round(3)

    # Extract 25 m DEM checkpoint stats (raw uncarved vs final carved) + Chuong Duong 08h30 check
    dem_checkpoints: dict[str, dict[str, Any]] = {}
    for key, wid, label in checkpoint_specs:
        coords = [nodes[k] for k in ways[wid]["nodes"] if k in nodes]
        g_wgs = Polygon(coords) if coords[0] == coords[-1] else LineString(coords)
        g_utm = _project_geom(g_wgs, to_utm)
        mask25 = geometry_mask(
            [g_utm], out_shape=dem_raw.shape, transform=dst_transform, invert=True, all_touched=True
        )
        v_raw25 = dem_raw[mask25]
        v_fin25 = dem_final[mask25]
        rec = dict(checkpoints_30m[key])
        rec.update(
            {
                "dem_25m_raw_n": int(len(v_raw25)),
                "dem_25m_raw_min_m": round(float(v_raw25.min()), 3),
                "dem_25m_raw_p25_m": round(float(np.percentile(v_raw25, 25)), 3),
                "dem_25m_raw_median_m": round(float(np.median(v_raw25)), 3),
                "dem_25m_raw_max_m": round(float(v_raw25.max()), 3),
                "dem_25m_final_min_m": round(float(v_fin25.min()), 3),
                "dem_25m_final_p25_m": round(float(np.percentile(v_fin25, 25)), 3),
                "dem_25m_final_median_m": round(float(np.median(v_fin25)), 3),
                "dem_25m_final_max_m": round(float(v_fin25.max()), 3),
            }
        )
        if key == "chuong_duong":
            # Compare against 08h30 27/10/2025 observation (0.5-0.7 m flooded, Hue Ngay Nay)
            flooded_0830 = _flood_fill_8conn(dem_final, river_carve_mask, oct2025_0830_level_m)
            cd_depths = np.where(
                flooded_0830[mask25],
                np.maximum(0.0, oct2025_0830_level_m - v_raw25),
                0.0,
            )
            sim_pct = round(100.0 * float(flooded_0830[mask25].mean()), 1)
            sim_med = round(float(np.median(cd_depths)), 3)
            sim_p75 = round(float(np.percentile(cd_depths, 75)), 3)
            sim_max = round(float(cd_depths.max()), 3)
            rec["comparison_oct2025_0830"] = {
                "kim_long_pchip_0830_m": round(oct2025_0830_level_m, 4),
                "observed_depth_range_m": [0.5, 0.7],
                "observed_source": "https://huengaynay.vn/chinh-tri-xa-hoi/theo-dong-thoi-su/di-doi-hang-hoa-va-tam-thoi-dong-cua-quay-cac-ho-kinh-doanh-o-duong-chuong-duong-159244.html",
                "simulated_flooded_cells_pct": sim_pct,
                "simulated_depth_min_m": round(float(cd_depths.min()), 3),
                "simulated_depth_median_m": sim_med,
                "simulated_depth_p75_m": sim_p75,
                "simulated_depth_max_m": sim_max,
                "discrepancy_note": (
                    f"Không hạ nền phố để ép khớp. So với mốc 0,5-0,7 m ghi nhận lúc 08h30 ngày 27/10/2025, "
                    f"tính trực tiếp từ FABDEM V1-2 25 m và mực Kim Long {oct2025_0830_level_m:.2f} m cho "
                    f"{sim_pct:.1f}% ô tuyến ngập với trung vị {sim_med:.2f} m, p75 {sim_p75:.2f} m và tối đa {sim_max:.2f} m. "
                    f"Trung vị thấp hơn nhẹ do sai khác mốc đứng Hòn Dấu - EGM2008, độ dốc mặt nước và ô 25 m; "
                    f"được kiểm tra độ nhạy ±0,30 m ở Pha 4."
                ),
            }
        dem_checkpoints[key] = rec

    # Flooded land fraction diagnostics at key Kim Long reference stages
    land_mask = ~river_carve_mask
    flood_extent_pct: dict[str, float] = {}
    for lvl in (2.00, 2.91, 3.50, 3.75, 4.30, 5.05):
        fl = _flood_fill_8conn(dem_final, river_carve_mask, lvl)
        flood_extent_pct[f"{lvl:.2f}m"] = round(
            100.0 * float((fl & land_mask).sum()) / float(land_mask.sum()), 2
        )

    dem_info: dict[str, Any] = {
        "source": "FABDEM V1-2 (N16E107_FABDEM_V1-2.tif)",
        "citation": "Hawker et al. (2022), Environ. Res. Lett. 17 024016, doi:10.1088/1748-9326/ac4d4f",
        "dataset_doi": "10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn",
        "license": "CC BY-NC-SA 4.0 (University of Bristol)",
        "tile_url": FABDEM_TILE_URL,
        "resampling": "bilinear (~30 m WGS84 -> 25 m EPSG:32648)",
        "cellsize_m": DEM_CELLSIZE_M,
        "ncols": ncols,
        "nrows": nrows,
        "total_cells": int(ncols * nrows),
        "nodata": DEM_NODATA,
        "river_carve_max_elev_m": RIVER_CARVE_MAX_ELEV_M,
        "river_carved_cells": int(river_carve_mask.sum()),
        "land_cells_modified": 0,
        "raw_backup_asc": str(DEM_RAW_BACKUP_PATH.relative_to(GIS_METADATA_PATH.parent.parent.parent)),
        "vertical_datum_verification": {
            "kim_long_station_datum": "Hệ độ cao quốc gia Việt Nam (mốc 0 Hòn Dấu, Hải Phòng); BĐ I = 1,0 m, BĐ II = 2,0 m, BĐ III = 3,5 m.",
            "fabdem_vertical_datum": "EGM2008 orthometric height (geoid toàn cầu).",
            "water_surface_assumption": (
                "Kịch bản cơ sở (water_level_offset_m = 0,0 m) dùng trực tiếp mực nước trạm Kim Long "
                "làm mặt nước ngang cho vùng hạ lưu trung tâm (~3,2 x 3,3 km) và lan ngập liên thông 8 hướng từ lòng sông."
            ),
            "uncertainty_and_sensitivity": (
                "Do chưa có lưới quy đổi chính xác Hòn Dấu <-> EGM2008 tại Huế, chưa có đường mặt nước 2D thủy lực "
                "dọc sông Hương và cao độ nền/sàn nhà, Pha 4 chạy kiểm tra độ nhạy water_level_offset_m ∈ {-0,30, 0,0, +0,30} m. "
                "Chiếu tọa độ ngang EPSG:32648 không giải quyết sai lệch mốc đứng."
            ),
        },
        "stats_raw_25m": {
            "min_m": round(float(dem_raw.min()), 3),
            "p25_m": round(float(np.percentile(dem_raw, 25)), 3),
            "median_m": round(float(np.median(dem_raw)), 3),
            "mean_m": round(float(dem_raw.mean()), 3),
            "p75_m": round(float(np.percentile(dem_raw, 75)), 3),
            "max_m": round(float(dem_raw.max()), 3),
        },
        "stats_final_25m": {
            "min_m": round(float(dem_final.min()), 3),
            "mean_m": round(float(dem_final.mean()), 3),
            "max_m": round(float(dem_final.max()), 3),
            "river_cells_max_m": round(float(dem_final[river_carve_mask].max()), 3),
            "land_min_m": round(float(dem_final[land_mask].min()), 3),
            "land_median_m": round(float(np.median(dem_final[land_mask])), 3),
            "land_max_m": round(float(dem_final[land_mask].max()), 3),
        },
        "land_flooded_8conn_pct_by_stage": flood_extent_pct,
        "checkpoints": dem_checkpoints,
    }
    return dem_raw, dem_final, river_carve_mask, dst_transform, dem_info


# ------------------------------------------------------------------------------
# 4. Road network & bridges (roads.shp)
# ------------------------------------------------------------------------------


def _is_bridge_way(way_id: int, tags: dict[str, Any]) -> bool:
    if way_id in (
        OSM_IDS_HUE["phu_luu_bridge_way"],
        OSM_IDS_HUE["dap_da_way"],
        174759688,  # Cau Truong Tien (layer=2, missing bridge=yes in OSM)
    ):
        return True
    bval = str(tags.get("bridge") or "").strip().lower()
    if bval and bval != "no":
        return True
    nm = str(tags.get("name") or "").strip().lower()
    layer_str = str(tags.get("layer") or "0")
    try:
        layer_int = int(layer_str)
    except ValueError:
        layer_int = 0
    if nm.startswith("cầu ") and layer_int >= 1:
        return True
    return False


def _segment_dem_percentile(
    geom: LineString,
    dem_raw: np.ndarray,
    transform: rasterio.Affine,
    q: float = 25.0,
) -> float:
    n_samples = max(3, int(math.ceil(geom.length / 10.0)) + 1)
    vals = []
    for i in range(n_samples):
        pt = geom.interpolate(i / (n_samples - 1), normalized=True)
        vals.append(_sample_grid_value(dem_raw, transform, pt.x, pt.y))
    return float(np.percentile(vals, q))


def _turn_deflection_deg(p_prev: tuple[float, float], p_mid: tuple[float, float], p_next: tuple[float, float]) -> float:
    v1 = (p_mid[0] - p_prev[0], p_mid[1] - p_prev[1])
    v2 = (p_next[0] - p_mid[0], p_next[1] - p_mid[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def build_roads(
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, dict[str, Any]],
    clip_box: Polygon,
    water_info: dict[str, Any],
    dem_raw: np.ndarray,
    flood_levels: np.ndarray,
    transform: rasterio.Affine,
    to_utm: Transformer,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Build connected Hue road network with layer/node splits, <=200 m merges, bridges, and 4 critical segments."""
    allowed_set = set(ALLOWED_HIGHWAYS)
    critical_way_ids = {
        OSM_IDS_HUE["dap_da_way"],
        OSM_IDS_HUE["phu_luu_bridge_way"],
        OSM_IDS_HUE["chuong_duong_way"],
        OSM_IDS_HUE["nguyen_cong_tru_way"],
    }

    # Step 1: Collect buffered OSM highway ways and count OSM node incidence
    # Note: OSM only shares node IDs at real same-layer junctions (grade-separated
    # bridges/overpasses do NOT share nodes with underpasses), so splitting on shared
    # OSM node IDs preserves layer separation cleanly.
    kept_ways: list[dict[str, Any]] = []
    node_way_counts: Counter[int] = Counter()
    node_xy_utm: dict[int, tuple[float, float]] = {}

    for wid, w in sorted(ways.items()):
        t = w.get("tags", {})
        hw = t.get("highway")
        if hw not in allowed_set:
            continue
        if t.get("access") in ("no", "private"):
            continue
        if t.get("tunnel") == "yes" or t.get("area") == "yes":
            continue
        if t.get("construction") or t.get("proposed"):
            continue
        nds = [k for k in w.get("nodes", []) if k in nodes]
        if len(nds) < 2:
            continue
        kept_ways.append(
            {
                "way_id": wid,
                "nodes": nds,
                "highway": hw,
                "name": str(t.get("name") or "").strip(),
                "is_bridge": 1 if _is_bridge_way(wid, t) else 0,
                "layer": str(t.get("layer") or "0"),
            }
        )
        for k in nds:
            node_way_counts[k] += 1
            if k not in node_xy_utm:
                x, y = to_utm.transform(*nodes[k])
                node_xy_utm[k] = (float(x), float(y))
        # Also mark interior repeated nodes (self-loops) as junctions
        for k, cnt in Counter(nds).items():
            if cnt > 1:
                node_way_counts[k] += 2

    # Step 2: Build buffered graph on OSM nodes (before clipping) and take its largest component
    buf_graph = nx.MultiGraph()
    raw_edges: list[dict[str, Any]] = []
    for kw in kept_ways:
        nds = kw["nodes"]
        wid = kw["way_id"]
        # Split way at true junctions (endpoints or shared OSM nodes)
        split_idx = [0]
        for i in range(1, len(nds) - 1):
            if node_way_counts[nds[i]] > 1:
                split_idx.append(i)
        split_idx.append(len(nds) - 1)
        for a_i, b_i in zip(split_idx, split_idx[1:]):
            seg_nodes = nds[a_i : b_i + 1]
            if len(seg_nodes) < 2:
                continue
            coords = [node_xy_utm[k] for k in seg_nodes]
            geom = LineString(coords)
            if geom.length < 0.5:
                continue
            u, v = seg_nodes[0], seg_nodes[-1]
            eid = len(raw_edges)
            rec = {
                "eid": eid,
                "u": u,
                "v": v,
                "way_id": wid,
                "highway": kw["highway"],
                "name": kw["name"],
                "is_bridge": kw["is_bridge"],
                "layer": kw["layer"],
                "geom": geom,
            }
            raw_edges.append(rec)
            buf_graph.add_edge(u, v, key=eid)

    buf_largest = max(nx.connected_components(buf_graph), key=len)
    buf_nodes_total = buf_graph.number_of_nodes()
    buf_nodes_lcc = len(buf_largest)

    # Step 3: Clip edges in buffered LCC to clip_box
    clipped_segments: list[dict[str, Any]] = []
    for rec in raw_edges:
        if rec["u"] not in buf_largest or rec["v"] not in buf_largest:
            continue
        clipped = rec["geom"].intersection(clip_box)
        if clipped.is_empty:
            continue
        for ls in _extract_linestrings(clipped):
            if ls.length < 0.5:
                continue
            clipped_segments.append(
                {
                    "way_id": rec["way_id"],
                    "highway": rec["highway"],
                    "name": rec["name"],
                    "is_bridge": rec["is_bridge"],
                    "layer": rec["layer"],
                    "geom": ls,
                }
            )

    # Step 4: Build clipped graph (snapped to 0.01 m endpoint keys) and keep LCC inside clip_box
    def _pt_key(pt: tuple[float, float]) -> tuple[float, float]:
        return (round(pt[0], 2), round(pt[1], 2))

    clip_graph = nx.MultiGraph()
    for idx, seg in enumerate(clipped_segments):
        coords = list(seg["geom"].coords)
        uk, vk = _pt_key(coords[0]), _pt_key(coords[-1])
        if uk == vk:
            continue
        clip_graph.add_edge(uk, vk, key=idx, **seg)

    comps_clipped = sorted(nx.connected_components(clip_graph), key=len, reverse=True)
    main_nodes = comps_clipped[0]
    dropped_clipped_stubs = sum(len(c) for c in comps_clipped[1:])
    main_graph = clip_graph.subgraph(main_nodes).copy()

    # Step 5: Merge collinear degree-2 vertices up to ROAD_MAX_MERGE_LEN_M (200 m),
    # strictly separating bridges from approaches, preserving subzone & critical way boundaries.
    # First assign subzone to every segment before merging.
    for _, _, _, data in main_graph.edges(keys=True, data=True):
        mid = data["geom"].interpolate(0.5, normalized=True)
        if data["way_id"] == OSM_IDS_HUE["phu_luu_bridge_way"]:
            data["subzone"] = "con_hen"
        elif data["way_id"] == OSM_IDS_HUE["dap_da_way"]:
            data["subzone"] = "phu_hoi_vy_da"
        else:
            data["subzone"] = _assign_subzone(mid, water_info["subzone_polys"])

    merged = True
    while merged:
        merged = False
        for node in list(main_graph.nodes()):
            if main_graph.degree(node) != 2:
                continue
            inc = list(main_graph.edges(node, keys=True, data=True))
            if len(inc) != 2:
                continue
            (u1, v1, k1, d1), (u2, v2, k2, d2) = inc
            # Never merge loops or across different attributes / bridges / critical ways
            other1 = v1 if u1 == node else u1
            other2 = v2 if u2 == node else u2
            if other1 == other2:
                continue
            if (
                d1["is_bridge"] != d2["is_bridge"]
                or d1["highway"] != d2["highway"]
                or d1["name"] != d2["name"]
                or d1["subzone"] != d2["subzone"]
                or d1["layer"] != d2["layer"]
                or (d1["way_id"] in critical_way_ids) != (d2["way_id"] in critical_way_ids)
                or (d1["way_id"] in critical_way_ids and d1["way_id"] != d2["way_id"])
            ):
                continue
            new_len = d1["geom"].length + d2["geom"].length
            if new_len > ROAD_MAX_MERGE_LEN_M:
                continue
            # Orient both geometries so node is between them
            c1 = list(d1["geom"].coords)
            c2 = list(d2["geom"].coords)
            if _pt_key(c1[-1]) != node:
                c1 = list(reversed(c1))
            if _pt_key(c2[0]) != node:
                c2 = list(reversed(c2))
            if _pt_key(c1[-1]) != node or _pt_key(c2[0]) != node:
                continue
            # Check collinearity (deflection <= 30 deg at degree-2 junction)
            defl = _turn_deflection_deg(c1[-2], c1[-1], c2[1])
            if defl > 30.0:
                continue
            comb_geom = LineString(c1 + c2[1:])
            new_attr = dict(d1)
            new_attr["geom"] = comb_geom
            main_graph.remove_edge(u1, v1, key=k1)
            main_graph.remove_edge(u2, v2, key=k2)
            main_graph.remove_node(node)
            main_graph.add_edge(other1, other2, **new_attr)
            merged = True
            break

    # Step 6: Compute pass_lvl (scenario parameter on Kim Long gauge scale) and mark 4 critical roads
    rows: list[dict[str, Any]] = []
    geoms: list[LineString] = []
    way_ids_out: list[int] = []

    edges_sorted = sorted(
        main_graph.edges(keys=True, data=True),
        key=lambda e: (e[3]["way_id"], round(e[3]["geom"].centroid.x, 1), round(e[3]["geom"].centroid.y, 1)),
    )

    for idx, (_, _, _, data) in enumerate(edges_sorted, start=1):
        geom: LineString = data["geom"]
        wid: int = int(data["way_id"])
        name: str = data["name"]
        name_l = name.lower()
        is_br: int = int(data["is_bridge"])

        if wid == OSM_IDS_HUE["dap_da_way"]:
            pass_lvl = ROAD_PASS_LEVEL_RULES_M["dap_da"]
        elif wid == OSM_IDS_HUE["phu_luu_bridge_way"]:
            pass_lvl = ROAD_PASS_LEVEL_RULES_M["phu_luu"]
        elif is_br == 1 and any(kw in name_l for kw in HIGH_BRIDGE_NAME_KEYWORDS):
            pass_lvl = ROAD_PASS_LEVEL_RULES_M["high_bridge"]
        elif is_br == 1:
            # Secondary moat/canal bridges: sample p75 uncarved DEM at endpoints + 0.35 m (min 4.80 m)
            ep_elevs = [
                _sample_grid_value(dem_raw, transform, geom.coords[0][0], geom.coords[0][1]),
                _sample_grid_value(dem_raw, transform, geom.coords[-1][0], geom.coords[-1][1]),
            ]
            pass_lvl = round(max(max(ep_elevs) + ROAD_PASS_LEVEL_RULES_M["surface_road_depth_threshold"], 4.80), 2)
        else:
            p25 = _segment_dem_percentile(geom, dem_raw, transform, q=25.0)
            pass_lvl = round(p25 + ROAD_PASS_LEVEL_RULES_M["surface_road_depth_threshold"], 2)

        rows.append(
            {
                "road_id": idx,
                "name": name[:80],
                "highway": data["highway"][:24],
                "subzone": data["subzone"],
                "length_m": round(float(geom.length), 1),
                "is_bridge": is_br,
                "pass_lvl": float(pass_lvl),
                "is_crit": 0,
            }
        )
        geoms.append(geom)
        way_ids_out.append(wid)

    roads_gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=CRS_UTM)
    roads_gdf["wet_lvl"] = road_wet_levels(roads_gdf.geometry, flood_levels, transform)
    way_series = pd.Series(way_ids_out, index=roads_gdf.index)

    # Mark EXACTLY 4 representative critical segments (Dap Da, Phu Luu, Chuong Duong, Nguyen Cong Tru)
    crit_targets = [
        ("dap_da", OSM_IDS_HUE["dap_da_way"]),
        ("phu_luu", OSM_IDS_HUE["phu_luu_bridge_way"]),
        ("chuong_duong", OSM_IDS_HUE["chuong_duong_way"]),
        ("nguyen_cong_tru", OSM_IDS_HUE["nguyen_cong_tru_way"]),
    ]
    critical_details: list[dict[str, Any]] = []
    for label_key, wid in crit_targets:
        cand_idx = roads_gdf.index[way_series == wid]
        assert len(cand_idx) > 0, f"Critical road {label_key} (way/{wid}) missing from road graph!"
        # Pick the longest segment of that way as the single representative monitoring segment
        best_idx = roads_gdf.loc[cand_idx, "length_m"].idxmax()
        roads_gdf.loc[best_idx, "is_crit"] = 1
        r = roads_gdf.loc[best_idx]
        critical_details.append(
            {
                "key": label_key,
                "osm_way_id": wid,
                "road_id": int(r["road_id"]),
                "name": str(r["name"]),
                "highway": str(r["highway"]),
                "subzone": str(r["subzone"]),
                "length_m": float(r["length_m"]),
                "is_bridge": int(r["is_bridge"]),
                "pass_lvl": float(r["pass_lvl"]),
                "wet_lvl": float(r["wet_lvl"]),
            }
        )

    assert int((roads_gdf["is_crit"] == 1).sum()) == NUM_CRITICAL_ROADS

    # Step 7: Connectivity QC — dry network is 1 component; removing Phu Luu disconnects Con Hen!
    qc_graph = nx.Graph()
    for idx, r in roads_gdf.iterrows():
        coords = list(r.geometry.coords)
        uk, vk = _pt_key(coords[0]), _pt_key(coords[-1])
        qc_graph.add_edge(uk, vk, road_id=int(r["road_id"]), way_id=int(way_series.loc[idx]), subzone=r["subzone"])
    assert nx.number_connected_components(qc_graph) == 1, "Clipped dry road network is not 1 connected component!"

    con_hen_nodes = {
        n
        for u, v, d in qc_graph.edges(data=True)
        if d["subzone"] == "con_hen" and d["way_id"] != OSM_IDS_HUE["phu_luu_bridge_way"]
        for n in (u, v)
    }
    mainland_nodes = {
        n
        for u, v, d in qc_graph.edges(data=True)
        if d["subzone"] == "phu_hoi_vy_da"
        for n in (u, v)
    }
    assert con_hen_nodes and mainland_nodes
    sample_ch = next(iter(con_hen_nodes))
    sample_ml = next(iter(mainland_nodes))
    connected_before = nx.has_path(qc_graph, sample_ch, sample_ml)

    qc_no_pl = qc_graph.copy()
    qc_no_pl.remove_edges_from(
        [(u, v) for u, v, d in qc_graph.edges(data=True) if d["way_id"] == OSM_IDS_HUE["phu_luu_bridge_way"]]
    )
    connected_after_no_pl = nx.has_path(qc_no_pl, sample_ch, sample_ml)
    assert connected_before and not connected_after_no_pl, (
        f"Phu Luu cut-edge check failed! before={connected_before}, after={connected_after_no_pl}"
    )

    # Check Dap Da presence
    dap_da_segments = roads_gdf[way_series == OSM_IDS_HUE["dap_da_way"]]
    phu_luu_segments = roads_gdf[way_series == OSM_IDS_HUE["phu_luu_bridge_way"]]

    road_info: dict[str, Any] = {
        "buffered_query_deg": ROAD_QUERY_BUFFER_DEG,
        "buffered_nodes_total": buf_nodes_total,
        "buffered_nodes_lcc": buf_nodes_lcc,
        "clipped_disconnected_stub_nodes_dropped": int(dropped_clipped_stubs),
        "segments_total": int(len(roads_gdf)),
        "bridge_segments": int((roads_gdf["is_bridge"] == 1).sum()),
        "total_length_km": round(float(roads_gdf["length_m"].sum() / 1000.0), 3),
        "dry_connected_components": 1,
        "phu_luu_segments": int(len(phu_luu_segments)),
        "dap_da_segments": int(len(dap_da_segments)),
        "con_hen_connected_dry": bool(connected_before),
        "con_hen_connected_without_phu_luu": bool(connected_after_no_pl),
        "by_subzone": {
            sz: int((roads_gdf["subzone"] == sz).sum()) for sz in SUBZONES
        },
        "critical_roads": critical_details,
        "closure_rule": (
            "Đường mặt đất đóng khi H >= pass_lvl và H >= wet_lvl. wet_lvl là mực nước thấp nhất "
            "lan từ sông theo 8 hướng đến một ô chứa đoạn đường có chiều dài dương. "
            "Cầu và tràn (is_bridge=1) chỉ dùng pass_lvl. H đã gồm độ lệch kịch bản."
        ),
        "pass_lvl_scenario_note": (
            "Các giá trị pass_lvl (Đập Đá 2,05 m, Phú Lưu 3,65 m, cầu cao >= 6,50 m, đường mặt đất p25+0,35 m) "
            "là tham số kịch bản theo thang Kim Long, không phải giờ đóng cầu thực tế hay chỉ dẫn an toàn."
        ),
    }
    return roads_gdf, road_info


# ------------------------------------------------------------------------------
# 5. Buildings: Microsoft footprints + OSM attributes + 50 m clustering
# ------------------------------------------------------------------------------


def _parse_levels(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # Handle strings like "2", "2.0", "2;3" -> take conservative int if clean numeric
    try:
        f = float(s.replace(",", "."))
        if f >= 1.0 and f <= 60.0:
            return int(round(f))
    except ValueError:
        pass
    return None


def split_by_elevation(elevations: list[float], limit_m: float) -> list[list[int]]:
    """Pack each lowest remaining footprint with all neighbours within the span.

    Compare integer millimetres, the precision of the exported elevations.
    The stable sort also makes repeated heights and the exact boundary deterministic.
    """
    heights = [round(z * 1000) for z in elevations]
    limit = round(limit_m * 1000)
    groups: list[list[int]] = []
    for i in sorted(range(len(heights)), key=heights.__getitem__):
        if not groups or heights[i] - heights[groups[-1][0]] > limit:
            groups.append([])
        groups[-1].append(i)
    return groups


def build_buildings(
    caches: dict[str, Path],
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, dict[str, Any]],
    rels: dict[int, dict[str, Any]],
    bounds: tuple[float, float, float, float],
    wgs_win_utm: Polygon,
    water_info: dict[str, Any],
    roads_gdf: gpd.GeoDataFrame,
    dem_raw: np.ndarray,
    transform: rasterio.Affine,
    to_utm: Transformer,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter Microsoft building footprints, join OSM tags, cluster on 50 m grid within subzones."""
    xmin, ymin, _, _ = bounds

    # Load Microsoft Global ML Building Footprints from both quadkeys
    ms_geoms_wgs: list[sh.Geometry] = []
    for key in ("ms_132213000", "ms_132213001"):
        with gzip.open(caches[key], "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ms_geoms_wgs.append(shape(json.loads(line)["geometry"]))

    raw_ms_loaded = len(ms_geoms_wgs)
    gs = gpd.GeoSeries(ms_geoms_wgs, crs=CRS_WGS84).to_crs(CRS_UTM)
    gs = gs.make_valid().simplify(BUILDING_SIMPLIFY_TOL_M, preserve_topology=True)

    # Extract clean single polygons
    polys: list[Polygon] = []
    for g in gs:
        p_list = _extract_polygons(g)
        if p_list:
            polys.append(max(p_list, key=lambda p: p.area))

    poly_gs = gpd.GeoSeries(polys, crs=CRS_UTM)
    areas = poly_gs.area.to_numpy()
    cents = poly_gs.centroid
    valid_mask = poly_gs.is_valid.to_numpy() & (areas >= MIN_BUILDING_AREA_M2)
    in_win_mask = cents.within(wgs_win_utm).to_numpy()

    # Check against all water bodies (centroid not in water AND overlap <= 30%)
    all_water = water_info["all_water_union"]
    conn_river = water_info["connected_river_union"]
    cand_idx = np.where(valid_mask & in_win_mask)[0]
    basic_in_window_count = int(len(cand_idx))

    # Fast STRtree distance check to dry connected road network (<= 220 m)
    road_tree = sh.STRtree(roads_gdf.geometry.to_numpy())
    cand_cents = cents.iloc[cand_idx].to_numpy()
    near_hits = road_tree.query(cand_cents, predicate="dwithin", distance=MAX_BUILDING_ROAD_DIST_M)
    near_road_mask = np.zeros(len(cand_idx), dtype=bool)
    near_road_mask[near_hits[0]] = True

    kept_polys: list[Polygon] = []
    kept_areas: list[float] = []
    kept_cents: list[Point] = []
    dropped_water_centroid = 0
    dropped_water_overlap = 0
    dropped_far_road = 0

    for local_i, orig_i in enumerate(cand_idx):
        p = polys[orig_i]
        c = cand_cents[local_i]
        a = float(areas[orig_i])
        if all_water.contains(c) or conn_river.contains(c):
            dropped_water_centroid += 1
            continue
        if p.intersects(all_water):
            ov = p.intersection(all_water).area
            if ov > MAX_BUILDING_RIVER_OVERLAP_RATIO * a:
                dropped_water_overlap += 1
                continue
        if not near_road_mask[local_i]:
            dropped_far_road += 1
            continue
        kept_polys.append(p)
        kept_areas.append(a)
        kept_cents.append(c)

    # Spatial join OSM building / amenity attributes (osm_name, osm_amenity, levels)
    osm_attr_polys: list[Polygon] = []
    osm_attr_meta: list[tuple[str, str, int | None]] = []
    for wid, w in ways.items():
        t = w.get("tags", {})
        if "building" not in t and "amenity" not in t:
            continue
        nds = w.get("nodes", [])
        if len(nds) < 4 or nds[0] != nds[-1] or not all(k in nodes for k in nds):
            continue
        p = sh.make_valid(_project_geom(Polygon([nodes[k] for k in nds]), to_utm))
        if p.is_empty or p.area < 10.0 or not p.intersects(wgs_win_utm):
            continue
        lv = _parse_levels(t.get("building:levels"))
        nm = str(t.get("name") or "").strip()
        am = str(t.get("amenity") or "").strip()
        if not nm and not am and lv is None:
            continue
        osm_attr_polys.append(_largest_polygon(p))
        osm_attr_meta.append((nm, am, lv))

    osm_tree = sh.STRtree(osm_attr_polys) if osm_attr_polys else None

    fp_records: list[dict[str, Any]] = []
    n_with_name = 0
    n_with_amenity = 0
    n_with_levels = 0

    for idx, (poly, area_m2, cent) in enumerate(zip(kept_polys, kept_areas, kept_cents), start=1):
        subzone = _assign_subzone(cent, water_info["subzone_polys"])
        land_block = _assign_land_block(cent, water_info["land_blocks"])
        # Rounding to centimetres can move a home across a 25 m cell boundary.
        x, y = round(cent.x, 6), round(cent.y, 6)
        elev_m = _sample_grid_value(dem_raw, transform, x, y)

        osm_name = ""
        osm_amenity = ""
        osm_levels: int | None = None
        if osm_tree is not None:
            matches = osm_tree.query(poly, predicate="intersects")
            # Prefer smallest containing/overlapping OSM building polygon for levels,
            # and campus polygon for amenity/name when building itself lacks them
            matched_items = []
            for m_i in matches:
                op = osm_attr_polys[m_i]
                ov_a = poly.intersection(op).area
                if ov_a >= 0.25 * min(area_m2, op.area):
                    matched_items.append((op.area, osm_attr_meta[m_i]))
            matched_items.sort(key=lambda item: item[0])
            for _, (nm, am, lv) in matched_items:
                if not osm_name and nm:
                    osm_name = nm
                if not osm_amenity and am:
                    osm_amenity = am
                if osm_levels is None and lv is not None:
                    osm_levels = lv

        if osm_name:
            n_with_name += 1
        if osm_amenity:
            n_with_amenity += 1
        if osm_levels is not None:
            n_with_levels += 1

        gx = int(math.floor((cent.x - xmin) / BUILDING_CLUSTER_CELL_M))
        gy = int(math.floor((cent.y - ymin) / BUILDING_CLUSTER_CELL_M))

        fp_records.append(
            {
                "footprint_id": idx,
                "subzone": subzone,
                "land_block": land_block,
                "gx": gx,
                "gy": gy,
                "x": x,
                "y": y,
                "area_m2": round(float(area_m2), 2),
                "elev_m": round(float(elev_m), 3),
                "levels": osm_levels,
                "osm_name": osm_name,
                "osm_amenity": osm_amenity,
                "geom": poly,
            }
        )

    # Group into 50 m clusters within (subzone, land_block), splitting cells whose
    # elevation spread exceeds BUILDING_CLUSTER_ELEV_SPLIT_M so flood state stays coherent
    cell_groups: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    for i, rec in enumerate(fp_records):
        cell_groups[(rec["subzone"], rec["land_block"], rec["gx"], rec["gy"])].append(i)

    final_clusters: list[list[int]] = []
    elev_split_cells = 0
    for key in sorted(cell_groups.keys()):
        idxs = cell_groups[key]
        elevs = [fp_records[i]["elev_m"] for i in idxs]
        groups = split_by_elevation(elevs, BUILDING_CLUSTER_ELEV_SPLIT_M)
        if len(groups) > 1:
            elev_split_cells += 1
        for group in groups:
            final_clusters.append([idxs[i] for i in group])

    # Build buildings.shp (representative = largest footprint; conserve exact area_m2 & n_foot)
    bld_rows: list[dict[str, Any]] = []
    bld_geoms: list[Polygon] = []

    for bld_id, member_idxs in enumerate(final_clusters, start=1):
        members = [fp_records[i] for i in member_idxs]
        rep = max(members, key=lambda r: r["area_m2"])
        # GAMA's polygon location can differ from its area centroid near cell edges.
        center = rep["geom"].centroid
        col, row = ~transform * (center.x, center.y)
        total_area = sum(r["area_m2"] for r in members)
        weighted_elev = sum(r["elev_m"] * r["area_m2"] for r in members) / total_area

        # Never infer cluster levels from a single building (Plan Section 5.1.3 #6):
        # Only populate levels > 0 when EVERY footprint in the cluster has known OSM levels.
        known_levels = [r["levels"] for r in members if r["levels"] is not None]
        cluster_levels = int(min(known_levels)) if len(known_levels) == len(members) else 0

        for r in members:
            r["bld_id"] = bld_id

        bld_rows.append(
            {
                "bld_id": bld_id,
                "subzone": rep["subzone"],
                "area_m2": round(float(total_area), 2),
                "n_foot": int(len(members)),
                "elev_m": round(float(weighted_elev), 3),
                "levels": cluster_levels,
                "dem_col": math.floor(col),
                "dem_row": math.floor(row),
            }
        )
        bld_geoms.append(rep["geom"])

    buildings_gdf = gpd.GeoDataFrame(bld_rows, geometry=bld_geoms, crs=CRS_UTM)

    # Export data/processed/buildings_footprints_hue.csv with exact Plan schema
    footprints_df = pd.DataFrame(
        [
            {
                "footprint_id": r["footprint_id"],
                "bld_id": r["bld_id"],
                "subzone": r["subzone"],
                "x": r["x"],
                "y": r["y"],
                "area_m2": round(float(r["area_m2"]), 2),
                "elev_m": r["elev_m"],
                "levels": "" if r["levels"] is None else int(r["levels"]),
                "osm_amenity": r["osm_amenity"],
            }
            for r in fp_records
        ]
    )
    grouped_elev = footprints_df.groupby("bld_id")["elev_m"]
    max_span = round(float((grouped_elev.max() - grouped_elev.min()).max()), 3)
    assert max_span <= BUILDING_CLUSTER_ELEV_SPLIT_M
    footprints_df.to_csv(BUILDINGS_FOOTPRINTS_PATH, index=False, encoding="utf-8", lineterminator="\n")

    # Verify exact area and footprint count conservation
    area_before = float(sum(r["area_m2"] for r in fp_records))
    area_after = float(buildings_gdf["area_m2"].sum())
    assert abs(area_before - area_after) < max(1.0, 1e-4 * area_before), (
        f"Building area conservation failed: before={area_before}, after={area_after}"
    )
    assert int(buildings_gdf["n_foot"].sum()) == len(footprints_df)

    # Check OSM building count in window for missing-coverage transparency
    osm_bld_count = 0
    for wid, w in ways.items():
        if "building" in w.get("tags", {}):
            nds = w.get("nodes", [])
            if len(nds) >= 4 and nds[0] == nds[-1] and all(k in nodes for k in nds):
                p = _project_geom(Polygon([nodes[k] for k in nds]), to_utm)
                if p.is_valid and p.area >= MIN_BUILDING_AREA_M2 and p.centroid.within(wgs_win_utm):
                    osm_bld_count += 1

    ms_meta = json.loads(caches["ms_meta"].read_text(encoding="utf-8"))
    con_hen_clusters = int((buildings_gdf["subzone"] == "con_hen").sum())
    if con_hen_clusters <= CON_HEN_MIN_CLUSTERS_WARN:
        print(f"  [WARN] Con Hen cluster count ({con_hen_clusters}) <= {CON_HEN_MIN_CLUSTERS_WARN}!")

    bld_info: dict[str, Any] = {
        "source": "Microsoft Global ML Building Footprints (Vietnam quadkeys 132213000, 132213001)",
        "catalog_url": ms_meta.get("catalog_url"),
        "quadkey_urls": ms_meta.get("quadkey_urls"),
        "license": "CDLA-Permissive-2.0 (Microsoft); OSM attribute enrichment © OpenStreetMap contributors (ODbL)",
        "raw_ms_polygons_loaded_in_cache": int(raw_ms_loaded),
        "ms_valid_ge20m2_in_window": int(basic_in_window_count),
        "dropped_centroid_in_water": int(dropped_water_centroid),
        "dropped_water_overlap_gt_30pct": int(dropped_water_overlap),
        "dropped_road_dist_gt_220m": int(dropped_far_road),
        "filtered_footprints_total": int(len(footprints_df)),
        "clusters_50m_total": int(len(buildings_gdf)),
        "clusters_elevation_split_cells": int(elev_split_cells),
        "cluster_elevation_limit_m": BUILDING_CLUSTER_ELEV_SPLIT_M,
        "cluster_max_elevation_span_m": max_span,
        "dem_cell": "dem_col,dem_row từ 0 ở góc tây bắc, lấy theo trọng tâm đa giác đại diện. Hộ dùng x,y nhà gốc.",
        "con_hen_clusters": con_hen_clusters,
        "con_hen_footprints": int((footprints_df["subzone"] == "con_hen").sum()),
        "osm_buildings_in_window_reference": int(osm_bld_count),
        "total_area_before_cluster_m2": round(area_before, 2),
        "total_area_after_cluster_m2": round(area_after, 2),
        "area_diff_m2": round(abs(area_before - area_after), 4),
        "by_subzone_clusters": {sz: int((buildings_gdf["subzone"] == sz).sum()) for sz in SUBZONES},
        "by_subzone_footprints": {sz: int((footprints_df["subzone"] == sz).sum()) for sz in SUBZONES},
        "osm_attribute_coverage": {
            "footprints_with_osm_name": int(n_with_name),
            "footprints_with_osm_amenity": int(n_with_amenity),
            "footprints_with_osm_levels": int(n_with_levels),
            "footprints_missing_osm_levels": int(len(footprints_df) - n_with_levels),
            "missing_levels_pct": round(100.0 * (len(footprints_df) - n_with_levels) / len(footprints_df), 2),
            "note": (
                "Không suy số tầng cho cả cụm từ một công trình; levels trong buildings.shp = 0 khi cụm có "
                "nhà thiếu thẻ building:levels trên OSM. Pha 2 dùng bảng buildings_footprints_hue.csv để gán "
                "has_upper_refuge theo tham số khai báo trong src/config.py."
            ),
        },
        "coverage_comparison_note": (
            "Dữ liệu Microsoft bao phủ đầy đủ 4 vùng nghiên cứu kể cả mũi Bắc Cồn Hến tới 16,490°B "
            "(không phát hiện vùng trắng lớn cần bổ sung nguồn thay thế)."
        ),
        "footprints_csv": str(BUILDINGS_FOOTPRINTS_PATH.relative_to(GIS_METADATA_PATH.parent.parent.parent)),
    }
    return buildings_gdf, footprints_df, bld_info


# ------------------------------------------------------------------------------
# 6. Rescue centers (6 real OSM facilities across both banks)
# ------------------------------------------------------------------------------


def build_rescue_centers(
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, dict[str, Any]],
    roads_gdf: gpd.GeoDataFrame,
    phu_luu_id: int,
    dem_raw: np.ndarray,
    flood_levels: np.ndarray,
    transform: rasterio.Affine,
    to_utm: Transformer,
    to_wgs: Transformer,
) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]]]:
    """Select 6 real OSM public facilities on both banks and verify accessibility by water stage."""
    road_union = unary_union(roads_gdf.geometry)

    # Prebuild road graphs at each reference stage to check stage-by-stage accessibility
    def _pt_key(pt: tuple[float, float]) -> tuple[float, float]:
        return (round(pt[0], 2), round(pt[1], 2))

    # Test two separate questions: is the fixed approach segment open, and
    # can the island reach it via Phu Luu? Neither describes every household.
    bridge = roads_gdf.loc[roads_gdf.road_id == phu_luu_id, "geometry"].item()
    bridge_end = _pt_key(bridge.coords[0])
    open_roads: dict[float, set[int]] = {}
    from_island: dict[float, set[tuple[float, float]]] = {}
    for stage_m in (0.0, 2.91, 3.50, 3.75, 4.30, 5.05):
        g = nx.Graph()
        open_roads[stage_m] = set()
        for r in roads_gdf.itertuples():
            if not road_is_cut(stage_m, r.pass_lvl, r.wet_lvl, r.is_bridge):
                coords = list(r.geometry.coords)
                g.add_edge(_pt_key(coords[0]), _pt_key(coords[-1]), road_id=int(r.road_id))
                open_roads[stage_m].add(int(r.road_id))
        from_island[stage_m] = (
            nx.node_connected_component(g, bridge_end)
            if phu_luu_id in open_roads[stage_m] else set()
        )

    rc_rows: list[dict[str, Any]] = []
    rc_geoms: list[Point] = []
    rc_details: list[dict[str, Any]] = []

    for spec in RESCUE_CENTER_SPECS:
        wid = spec["osm_way_id"]
        assert wid in ways, f"Rescue center OSM way/{wid} not found in cached OSM data!"
        nds = [k for k in ways[wid]["nodes"] if k in nodes]
        poly_wgs = Polygon([nodes[k] for k in nds])
        poly_utm = _project_geom(poly_wgs, to_utm)
        cent = poly_utm.centroid

        # Snap approach check to nearest road segment
        _, road_pt = nearest_points(cent, road_union)
        dist_road_m = float(cent.distance(road_pt))
        assert dist_road_m <= 150.0, f"Rescue center {spec['name']} too far from road: {dist_road_m:.1f} m"

        # Sample FABDEM ground elevation at centroid (uncarved)
        elev_m = round(_sample_grid_value(dem_raw, transform, cent.x, cent.y), 2)
        cap = int(spec["capacity"])
        assert RESCUE_CENTER_CAPACITY_MIN <= cap <= RESCUE_CENTER_CAPACITY_MAX

        # Keep the same entrance at every stage, even when a nearby street is cut.
        nearest_road_idx = roads_gdf.geometry.distance(cent).idxmin()
        entrance = roads_gdf.loc[nearest_road_idx]
        access_node = _pt_key(entrance.geometry.coords[0])
        ground_wet_level = _sample_grid_value(flood_levels, transform, cent.x, cent.y)

        usability_by_stage: dict[str, dict[str, Any]] = {}
        for stage_m, available in open_roads.items():
            road_open = entrance.road_id in available
            usability_by_stage[f"{stage_m:.2f}m"] = {
                "ground_dry": stage_m <= 0 or stage_m < ground_wet_level,
                "road_access_open": road_open,
                "route_via_phu_luu": road_open and access_node in from_island[stage_m],
                "usable_with_upper_floor": True,
            }

        lon, lat = to_wgs.transform(cent.x, cent.y)
        rc_rows.append(
            {
                "rc_id": int(spec["rc_id"]),
                "name": spec["name"][:80],
                "subzone": spec["subzone"],
                "elev_m": float(elev_m),
                "capacity": cap,
                "src_type": spec["src_type"],
            }
        )
        rc_geoms.append(cent)
        rc_details.append(
            {
                "rc_id": int(spec["rc_id"]),
                "osm_way_id": wid,
                "name": spec["name"],
                "address_post_2025": spec["address_post_2025"],
                "subzone": spec["subzone"],
                "bank": spec["bank"],
                "src_type": spec["src_type"],
                "elev_m": float(elev_m),
                "capacity_people": cap,
                "dist_to_road_m": round(dist_road_m, 1),
                "access_road_id": int(entrance.road_id),
                "wgs84_lon_lat": [round(float(lon), 6), round(float(lat), 6)],
                "utm_x_y": [round(float(cent.x), 2), round(float(cent.y), 2)],
                "floor_note": spec["floor_note"],
                "rationale": spec["rationale"],
                "usability_by_stage": usability_by_stage,
            }
        )

    rc_gdf = gpd.GeoDataFrame(rc_rows, geometry=rc_geoms, crs=CRS_UTM)
    assert len(rc_gdf) == NUM_RESCUE_CENTERS
    return rc_gdf, rc_details


# ------------------------------------------------------------------------------
# 7. Flood curves (PCHIP) & Official Bulletins + GAMA sync
# ------------------------------------------------------------------------------


def build_flood_curves() -> dict[str, dict[str, Any]]:
    """Build 901-row (minute 0..900) PCHIP flood curves for oct2025 & nov2023 and sync to GAMA."""
    ensure_directories()
    summary: dict[str, dict[str, Any]] = {}
    minutes = np.arange(0, SIM_TOTAL_MINUTES + 1, dtype=int)

    for flood in FLOOD_SCENARIOS:
        knots = KIM_LONG_KNOTS[flood]
        x_knots = np.array([k["minute"] for k in knots], dtype=np.float64)
        y_knots = np.array([k["water_level_m"] for k in knots], dtype=np.float64)
        pchip = PchipInterpolator(x_knots, y_knots)
        levels = pchip(minutes)

        df = pd.DataFrame(
            {
                "minute": minutes,
                "water_level_m": levels,
            }
        )
        out_path = FLOOD_CURVE_PATHS[flood]
        df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
        shutil.copy2(out_path, GAMA_INCLUDES_DIR / out_path.name)

        peak_idx = int(np.argmax(levels))
        summary[flood] = {
            "rows": int(len(df)),
            "start_05h_m": round(float(levels[0]), 4),
            "at_08h_180m": round(float(levels[180]), 4),
            "at_08h30_210m": round(float(levels[210]), 4),
            "at_11h_360m": round(float(levels[360]), 4),
            "at_17h_720m": round(float(levels[720]), 4),
            "end_20h_900m": round(float(levels[900]), 4),
            "peak_m": round(float(levels[peak_idx]), 4),
            "peak_minute": peak_idx,
            "knots_used": knots,
        }
    return summary


def build_official_bulletins() -> dict[str, int]:
    """Shared public information for all scenarios, separate from the gauge curves.

    Use a documented issue time or a contemporary publication as a proxy.
    Channels and validity windows are modelling assumptions unless specified.
    """
    ensure_directories()

    bulletins_by_flood: dict[str, list[dict[str, Any]]] = {
        "oct2025": [
            {
                "bulletin_id": "OCT25_B01",
                "observed_at": "2025-10-25T20:00+07:00",
                "issued_at": "2025-10-25T21:00+07:00",
                "valid_at": "2025-10-27T22:00+07:00",
                "subzone": "all",
                "channel": "kttv_hue_s",
                "message": "Đài KTTV TP Huế dự báo mưa to đến rất to từ đêm 25 đến đêm 27/10. Vùng thấp ở hạ du có nguy cơ ngập.",
                "source_url": "https://kttvtrungbo.org.vn/wp-content/uploads/2025/10/THUE_MLDR_20251025_2100.signed.pdf#page=1",
                "time_note": "Giờ phát KTTV ghi trên bản tin. Hiệu lực theo bảng mưa 22h ngày 25 đến 22h ngày 27/10.",
            },
            {
                "bulletin_id": "OCT25_B02",
                "observed_at": "2025-10-27T05:00+07:00",
                "issued_at": "2025-10-27T08:07+07:00",
                "valid_at": "2025-10-27T17:00+07:00",
                "subzone": "all",
                "channel": "pctt_official",
                "message": "Ban Chỉ huy Phòng thủ dân sự TP Huế ghi nhận mực nước Kim Long lúc 05h là 2,91 m. Sông Hương đang lên và có thể vượt báo động III.",
                "source_url": "https://tuoitre.vn/plo/mua-dac-biet-to-o-hue-lu-tran-qua-cao-toc-la-son-tuy-loan-109877742.htm",
                "time_note": "Pháp Luật TP.HCM dẫn số đo 05h.",
            },
            {
                "bulletin_id": "OCT25_B03",
                "observed_at": "2025-10-27T07:59+07:00",
                "issued_at": "2025-10-27T07:59+07:00",
                "valid_at": "2025-10-27T19:00+07:00",
                "subzone": "all",
                "channel": "hue_s_loudspeaker",
                "message": "TP Huế cảnh báo nguy cơ ngập diện rộng, trong đó có Vỹ Dạ. Sông Hương và sông Bồ có thể vượt báo động III vào khoảng 10h.",
                "source_url": "https://tuoitre.vn/nld/hue-phat-di-thong-bao-khan-canh-bao-lu-lut-196251027071507435.htm",
                "time_note": "Người Lao Động đưa tin về thông báo khẩn buổi sáng. Giờ quan trắc không rõ, lấy giờ đăng làm cận trên.",
            },
            {
                "bulletin_id": "OCT25_B04",
                "observed_at": "2025-10-27T08:00+07:00",
                "issued_at": "2025-10-27T09:00+07:00",
                "valid_at": "2025-10-27T14:00+07:00",
                "subzone": "all",
                "channel": "kttv_hue_s",
                "message": "Lúc 08h sông Hương lên 3,75 m, cao hơn báo động III 0,25 m. Một số khu vực hạ du và trung tâm Huế đã ngập.",
                "source_url": "https://baovanhoa.vn/doi-song/song-huong-vuot-bao-dong-3-nhieu-noi-tai-hue-phai-di-chuyen-bang-ghe-177206.html",
                "time_note": "Văn Hóa dẫn mực nước lúc 08h.",
            },
            {
                "bulletin_id": "OCT25_B05",
                "observed_at": "2025-10-27T08:30+07:00",
                "issued_at": "2025-10-27T11:41+07:00",
                "valid_at": "2025-10-27T12:00+07:00",
                "subzone": "dong_ba_gia_hoi",
                "channel": "market_management",
                "message": "Đến 08h30, đường Chương Dương gần chợ Đông Ba ngập 0,5–0,7 m. Ban quản lý chợ vận động tiểu thương chuyển hàng và tạm đóng quầy.",
                "source_url": "https://huengaynay.vn/chinh-tri-xa-hoi/theo-dong-thoi-su/di-doi-hang-hoa-va-tam-thoi-dong-cua-quay-cac-ho-kinh-doanh-o-duong-chuong-duong-159244.html",
                "time_note": "Huế Ngày Nay ghi nhận lúc 08h30, không xác định giờ thông báo nội bộ.",
            },
            {
                "bulletin_id": "OCT25_B06",
                "observed_at": "2025-10-27T10:00+07:00",
                "issued_at": "2025-10-27T10:49+07:00",
                "valid_at": "2025-10-27T18:00+07:00",
                "subzone": "phu_hoi_vy_da",
                "channel": "local_authority",
                "message": "Nước tại Đập Đá trên đường Nguyễn Công Trứ tăng gần 60 cm từ 07h đến 10h. Khu dân cư ven đường ngập sâu.",
                "source_url": "https://thanhnien.vn/tphue-du-bao-nuoc-lu-con-len-cao-185251027095407011.htm",
                "time_note": "Thanh Niên ghi nhận đến 10h.",
            },
            {
                "bulletin_id": "OCT25_B07",
                "observed_at": "2025-10-27T11:00+07:00",
                "issued_at": "2025-10-27T14:26+07:00",
                "valid_at": "2025-10-27T23:00+07:00",
                "subzone": "all",
                "channel": "kttv_hue_s",
                "message": "Tại Kim Long, mực nước lúc 11h là 4,30 m. Dự báo lũ trên sông Hương tiếp tục lên.",
                "source_url": "https://vtv.vn/du-bao-lu-lich-su-tren-cac-song-tai-thanh-pho-hue-100251027142745514.htm",
                "time_note": "VTV dẫn số đo lúc 11h.",
            },
            {
                "bulletin_id": "OCT25_B08",
                "observed_at": "2025-10-27T18:26+07:00",
                "issued_at": "2025-10-27T18:26+07:00",
                "valid_at": "2025-10-28T04:00+07:00",
                "subzone": "all",
                "channel": "hue_s_loudspeaker",
                "message": "Công điện 203/CĐ-TTg yêu cầu địa phương theo dõi mưa lũ, cập nhật cảnh báo cho người dân và chủ động ứng phó nguy cơ ngập lụt.",
                "source_url": "https://baochinhphu.vn/chi-dao-dieu-hanh-cua-chinh-phu-thu-tuong-chinh-phu-ngay-27-10-2025-102251027172127915.htm",
                "time_note": "Báo Chính phủ đăng nội dung công điện trong ngày. Không có giờ quan trắc, lấy mốc công bố.",
            },
        ],
        "nov2023": [
            {
                "bulletin_id": "NOV23_B01",
                "observed_at": "2023-11-14T19:21+07:00",
                "issued_at": "2023-11-14T19:21+07:00",
                "valid_at": "2023-11-15T12:00+07:00",
                "subzone": "phu_hoi_vy_da",
                "channel": "kttv_hue_s",
                "message": "Sông Hương lên nhanh, nước tràn qua Đập Đá. Tỉnh yêu cầu địa phương chuẩn bị sơ tán ở khu vực nguy hiểm và ưu tiên người dễ bị tổn thương.",
                "source_url": "https://baochinhphu.vn/mua-dac-biet-lon-tai-thua-thien-hue-lu-tren-song-huong-song-bo-dang-len-nhanh-102231114184923661.htm",
                "time_note": "Báo Chính phủ tường thuật chiều tối 14/11. Giờ quan trắc không rõ, lấy giờ đăng làm cận trên.",
            },
            {
                "bulletin_id": "NOV23_B02",
                "observed_at": "2023-11-14T21:00+07:00",
                "issued_at": "2023-11-14T22:58+07:00",
                "valid_at": "2023-11-15T18:00+07:00",
                "subzone": "all",
                "channel": "hue_s_loudspeaker",
                "message": "Cơ quan dự báo nhận định lũ sông Hương còn lên trong đêm 14 và sáng 15/11, có thể đạt đỉnh trên báo động III. Vùng trũng ven sông có nguy cơ ngập.",
                "source_url": "https://tuoitre.vn/mua-nhu-trut-lu-o-thua-thien-hue-quang-nam-tiep-tuc-len-trong-dem-nay-20231114221312208.htm",
                "time_note": "Tuổi Trẻ dẫn nhận định lúc 21h ngày 14/11.",
            },
            {
                "bulletin_id": "NOV23_B03",
                "observed_at": "2023-11-15T07:30+07:00",
                "issued_at": "2023-11-15T10:01+07:00",
                "valid_at": "2023-11-15T18:00+07:00",
                "subzone": "all",
                "channel": "pctt_official",
                "message": "Ban Chỉ huy PCTT và TKCN tỉnh cho biết mực nước Kim Long lúc 07h30 là 4,19 m và sông Hương tiếp tục lên.",
                "source_url": "https://baochinhphu.vn/song-huong-vuot-dinh-lu-nam-2020-tp-hue-ngap-sau-102231115090555183.htm",
                "time_note": "Báo Chính phủ dẫn số đo lúc 07h30.",
            },
            {
                "bulletin_id": "NOV23_B04",
                "observed_at": "2023-11-15T08:00+07:00",
                "issued_at": "2023-11-15T10:34+07:00",
                "valid_at": "2023-11-15T20:00+07:00",
                "subzone": "all",
                "channel": "kttv_hue_s",
                "message": "Mực nước Kim Long lúc 08h đạt 4,21 m. Tỉnh cảnh báo nguy cơ ngập kéo dài ở đô thị và vùng thấp, trong đó có TP Huế.",
                "source_url": "https://huengaynay.vn/chinh-tri-xa-hoi/canh-bao-ngap-lut-keo-dai-de-phong-lu-quet-sat-lo-dat-134940.html",
                "time_note": "Huế Ngày Nay dẫn số đo 08h và cảnh báo cấp tỉnh.",
            },
            {
                "bulletin_id": "NOV23_B05",
                "observed_at": "2023-11-15T10:13+07:00",
                "issued_at": "2023-11-15T10:13+07:00",
                "valid_at": "2023-11-15T23:00+07:00",
                "subzone": "phu_hoi_vy_da",
                "channel": "local_authority",
                "message": "Sáng 15/11, một số khu dân cư ở Phú Hội và Xuân Phú ngập hơn một mét.",
                "source_url": "https://vnexpress.net/lu-bua-vay-trung-tam-tp-hue-4677039.html",
                "time_note": "VnExpress ghi nhận trong buổi sáng. Giờ quan trắc không rõ, lấy giờ đăng làm cận trên.",
            },
            {
                "bulletin_id": "NOV23_B06",
                "observed_at": "2023-11-15T16:00+07:00",
                "issued_at": "2023-11-15T19:01+07:00",
                "valid_at": "2023-11-16T05:00+07:00",
                "subzone": "all",
                "channel": "hue_s_loudspeaker",
                "message": "Lúc 16h, sông Hương và sông Bồ đều trên báo động III. Thủ tướng yêu cầu rà soát khu vực nguy hiểm, sơ tán và tiếp tế cho người dân.",
                "source_url": "https://tuoitre.vn/thua-thien-hue-ngap-lut-dien-rong-thu-tuong-yeu-cau-khong-de-nguoi-dan-doi-ret-20231115184233506.htm",
                "time_note": "Tuổi Trẻ dẫn tình hình lúc 16h và chỉ đạo ứng phó trong ngày.",
            },
        ],
    }

    counts: dict[str, int] = {}
    for flood in FLOOD_SCENARIOS:
        # The first knot for November 2023 is on the previous evening.
        day = next(k for k in KIM_LONG_KNOTS[flood] if k["minute"] >= 0)
        start = datetime.fromisoformat(day["local_time"]).replace(hour=SIM_START_HOUR_VN, minute=0)
        for row in bulletins_by_flood[flood]:
            issued = datetime.fromisoformat(row["issued_at"])
            observed = datetime.fromisoformat(row["observed_at"])
            valid = datetime.fromisoformat(row["valid_at"])
            if not observed <= issued <= valid:
                raise ValueError(f"Invalid timeline for {row['bulletin_id']}")
            row["issued_min"] = int((issued - start).total_seconds() // 60)
            if row["bulletin_id"] != "OCT25_B01":
                row["time_note"] += " Giả định phát theo giờ đăng bài. Hạn hiệu lực là giả định."
        df = pd.DataFrame(bulletins_by_flood[flood])[OFFICIAL_BULLETIN_COLUMNS]
        df = df.sort_values(["issued_min", "bulletin_id"])
        out_path = OFFICIAL_BULLETINS_PATHS[flood]
        df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
        shutil.copy2(out_path, GAMA_INCLUDES_DIR / out_path.name)
        counts[flood] = int(len(df))
    return counts


# ------------------------------------------------------------------------------
# 8. Visual overview map (results/figures/gis_00_hue_study_area_overview.png)
# ------------------------------------------------------------------------------


def save_overview_preview(
    bounds: tuple[float, float, float, float],
    dem_final: np.ndarray,
    river_carve_mask: np.ndarray,
    river_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    rc_gdf: gpd.GeoDataFrame,
    dem_info: dict[str, Any],
) -> Path:
    """Export 2-panel 250 DPI Hue GIS & FABDEM V1-2 overview figure."""
    plt.rcParams["font.family"] = "Segoe UI" if "Segoe UI" in get_font_names() else "DejaVu Sans"
    xmin, ymin, xmax, ymax = bounds
    extent = [xmin, xmax, ymin, ymax]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.8), dpi=250, facecolor="white")
    halo = [pe.withStroke(linewidth=2.8, foreground="white")]

    # Panel A: Hue GIS layers
    ax = axes[0]
    ax.set_facecolor("#f7f6f1")

    # Isolated water vs connected rivers
    iso_water = river_gdf[river_gdf["is_source"] == 0]
    conn_water = river_gdf[river_gdf["is_source"] == 1]
    if len(iso_water) > 0:
        iso_water.plot(ax=ax, color="#cde8f0", edgecolor="#8ab8c7", linewidth=0.4, zorder=1)
    conn_water.plot(ax=ax, color="#4a90c2", edgecolor="#2b6b94", linewidth=0.5, zorder=2)

    subzone_colors = {
        "con_hen": "#d97706",
        "dong_ba_gia_hoi": "#e07a5f",
        "phu_hoi_vy_da": "#5f8d8b",
        "citadel_high": "#94a3b8",
    }
    subzone_labels_vi = {
        "con_hen": "Cồn Hến",
        "dong_ba_gia_hoi": "Đông Ba – Gia Hội",
        "phu_hoi_vy_da": "Phú Hội – Vỹ Dạ",
        "citadel_high": "Kinh thành (cao)",
    }
    for sz in SUBZONES:
        sub = buildings_gdf[buildings_gdf["subzone"] == sz]
        if len(sub) > 0:
            sub.plot(ax=ax, color=subzone_colors[sz], edgecolor="none", alpha=0.88, zorder=3)

    # Normal roads, bridges, and 4 critical segments
    norm_roads = roads_gdf[(roads_gdf["is_crit"] == 0) & (roads_gdf["is_bridge"] == 0)]
    br_roads = roads_gdf[(roads_gdf["is_crit"] == 0) & (roads_gdf["is_bridge"] == 1)]
    crit_roads = roads_gdf[roads_gdf["is_crit"] == 1]

    ax.add_collection(
        LineCollection(
            [np.asarray(g.coords) for g in norm_roads.geometry],
            colors="#475569",
            linewidths=0.55,
            alpha=0.85,
            zorder=4,
        )
    )
    if len(br_roads) > 0:
        br_roads.plot(ax=ax, color="#0f172a", linewidth=1.8, zorder=5)
    crit_roads.plot(ax=ax, color="#dc2626", linewidth=2.8, zorder=6)

    for r in crit_roads.itertuples():
        mid = r.geometry.interpolate(0.5, normalized=True)
        ax.annotate(
            r.name,
            xy=(mid.x, mid.y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#991b1b",
            path_effects=halo,
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#dc2626"},
            zorder=8,
        )

    rc_gdf.plot(ax=ax, color="#15803d", edgecolor="white", marker="P", markersize=95, zorder=7)
    rc_offsets = {1: (6, 6), 2: (6, 6), 3: (-26, 6), 4: (6, 6), 5: (6, 6), 6: (-26, 4)}
    for r in rc_gdf.itertuples():
        ox, oy = rc_offsets.get(int(r.rc_id), (5, 5))
        ax.annotate(
            f"RC{r.rc_id}",
            xy=(r.geometry.x, r.geometry.y),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#14532d",
            path_effects=halo,
            zorder=9,
        )

    # 500 m scale bar
    sb_x, sb_y = xmin + 130, ymin + 130
    ax.plot([sb_x, sb_x + 500], [sb_y, sb_y], color="#0f172a", lw=2.5, zorder=9, path_effects=halo)
    ax.text(sb_x + 250, sb_y + 45, "500 m", ha="center", fontsize=8.5, fontweight="bold", path_effects=halo, zorder=9)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_title("a. Các lớp GIS TP. Huế (EPSG:32648, ô gom nhà 50 m)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")

    handles_a = [
        Patch(facecolor="#4a90c2", label="Sông chính (Hương, Đông Ba, Như Ý)"),
        Patch(facecolor="#cde8f0", edgecolor="#8ab8c7", label="Mặt nước rời / Hào (≥ 5.000 m²)"),
    ]
    for sz in SUBZONES:
        cnt = int((buildings_gdf["subzone"] == sz).sum())
        handles_a.append(Patch(facecolor=subzone_colors[sz], label=f"{subzone_labels_vi[sz]} ({cnt} cụm)"))
    handles_a.extend(
        [
            Line2D([0], [0], color="#475569", lw=1.0, label=f"Đường bộ liên thông ({len(roads_gdf)} đoạn)"),
            Line2D([0], [0], color="#dc2626", lw=2.6, label="4 đoạn xung yếu (Đập Đá, Phú Lưu, C.Dương, N.C.Trứ)"),
            Line2D([0], [0], marker="P", color="w", markerfacecolor="#15803d", markersize=9, label="6 điểm trú giả lập (hai bờ)"),
        ]
    )
    ax.legend(handles=handles_a, loc="lower right", fontsize=7.2, framealpha=0.92)

    # Panel B: FABDEM V1-2 25 m + 8-connected flood zones at 3.50 / 4.30 / 5.05 m
    ax2 = axes[1]
    im = ax2.imshow(dem_final, extent=extent, origin="upper", cmap="terrain", vmin=0.5, vmax=7.0)
    fl_350 = _flood_fill_8conn(dem_final, river_carve_mask, 3.50) & (~river_carve_mask)
    fl_430 = _flood_fill_8conn(dem_final, river_carve_mask, 4.30) & (~river_carve_mask) & (~fl_350)
    fl_505 = _flood_fill_8conn(dem_final, river_carve_mask, 5.05) & (~river_carve_mask) & (~fl_350) & (~fl_430)

    overlay = np.zeros((*dem_final.shape, 4), dtype=np.float32)
    overlay[fl_350] = [0.07, 0.35, 0.72, 0.55]  # deep blue <= 3.50 m
    overlay[fl_430] = [0.23, 0.56, 0.88, 0.42]  # medium blue 3.50-4.30 m
    overlay[fl_505] = [0.55, 0.78, 0.96, 0.35]  # light blue 4.30-5.05 m
    ax2.imshow(overlay, extent=extent, origin="upper", zorder=3)

    conn_water.plot(ax=ax2, color="#1d5b8c", edgecolor="none", alpha=0.85, zorder=4)
    rc_gdf.plot(ax=ax2, color="#15803d", edgecolor="white", marker="P", markersize=95, zorder=6)

    cp_offsets = {
        "con_hen": (10, 6),
        "dap_da": (10, 12),
        "cho_dong_ba": (-105, 16),
        "chuong_duong": (-110, -24),
        "nguyen_cong_tru": (-20, -28),
    }
    for key, cp in dem_info["checkpoints"].items():
        cx, cy = cp["centroid_utm"]
        ox, oy = cp_offsets.get(key, (8, 8))
        ax2.scatter([cx], [cy], c="#f59e0b", edgecolors="#7c2d12", s=45, zorder=7)
        ax2.annotate(
            f"{cp['label']}\n(med {cp['dem_25m_raw_median_m']:.2f}m)",
            xy=(cx, cy),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold",
            color="#1e293b",
            path_effects=halo,
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#7c2d12"},
            zorder=8,
        )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Cao độ FABDEM V1-2 (m, EGM2008)")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_aspect("equal")
    ax2.set_title("b. Địa hình FABDEM V1-2 (25 m) & vùng ngập liên thông 8 hướng", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Easting (m)")
    ax2.set_ylabel("Northing (m)")

    handles_b = [
        Patch(facecolor=(0.07, 0.35, 0.72, 0.65), label=f"Ngập ở 3,50 m BĐ III ({dem_info['land_flooded_8conn_pct_by_stage']['3.50m']}%)"),
        Patch(facecolor=(0.23, 0.56, 0.88, 0.55), label=f"Mở rộng tới 4,30 m ({dem_info['land_flooded_8conn_pct_by_stage']['4.30m']}%)"),
        Patch(facecolor=(0.55, 0.78, 0.96, 0.50), label=f"Mở rộng tới 5,05 m ({dem_info['land_flooded_8conn_pct_by_stage']['5.05m']}%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f59e0b", markeredgecolor="#7c2d12", markersize=7, label="5 điểm kiểm tra cao độ"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#15803d", markersize=9, label="6 điểm trú giả lập"),
    ]
    ax2.legend(handles=handles_b, loc="lower right", fontsize=7.3, framealpha=0.92)

    fig.suptitle(
        "Khu vực nghiên cứu trung tâm hạ lưu sông Hương, TP. Huế (16,460–16,490°B · 107,576–107,606°Đ)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "© OpenStreetMap contributors (ODbL) · Microsoft Global ML Building Footprints (CDLA-Permissive-2.0) · FABDEM V1-2 (CC BY-NC-SA 4.0)",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.95])
    fig.savefig(GIS_OVERVIEW_FIGURE_PATH, dpi=250)
    plt.close(fig)
    return GIS_OVERVIEW_FIGURE_PATH


# ------------------------------------------------------------------------------
# Main orchestration
# ------------------------------------------------------------------------------


def prepare_gis_hue() -> dict[str, Any]:
    """Execute complete Phase 1 Hue GIS, DEM, hydrograph, bulletin, and preview pipeline."""
    ensure_directories()
    to_utm, to_wgs = _make_transformers()
    caches = ensure_raw_caches()

    wgs_win_utm, clip_box, bounds, ncols, nrows = compute_utm_grid_bounds(to_utm)
    xmin, ymin, xmax, ymax = bounds
    print(
        f"=== PREPARING HUE GIS ({CRS_UTM}) ===\n"
        f"  WGS84 bbox: lat=[{BBOX_WGS84['lat_min']}, {BBOX_WGS84['lat_max']}], "
        f"lon=[{BBOX_WGS84['lon_min']}, {BBOX_WGS84['lon_max']}]\n"
        f"  UTM grid  : x=[{xmin:.0f}, {xmax:.0f}] ({xmax - xmin:.0f} m), "
        f"y=[{ymin:.0f}, {ymax:.0f}] ({ymax - ymin:.0f} m), {ncols}x{nrows} ({ncols * nrows} cells)"
    )

    nodes, ways, rels = _load_osm_gz(caches["osm"])
    water_info = build_water_and_subzones(
        caches, nodes, ways, rels, clip_box, wgs_win_utm, to_utm, to_wgs
    )

    # Build flood curves & official bulletins first so 08h30 Kim Long level is exact
    curves_summary = build_flood_curves()
    bulletins_counts = build_official_bulletins()
    oct2025_0830_level_m = float(curves_summary["oct2025"]["at_08h30_210m"])

    dem_raw, dem_final, river_carve_mask, transform, dem_info = build_dem_and_checkpoints(
        caches["fabdem"],
        bounds,
        ncols,
        nrows,
        water_info,
        nodes,
        ways,
        to_utm,
        to_wgs,
        oct2025_0830_level_m,
    )

    flood_levels = connected_flood_levels(dem_final, river_carve_mask)
    roads_gdf, road_info = build_roads(
        nodes, ways, clip_box, water_info, dem_raw, flood_levels, transform, to_utm
    )
    buildings_gdf, footprints_df, bld_info = build_buildings(
        caches,
        nodes,
        ways,
        rels,
        bounds,
        wgs_win_utm,
        water_info,
        roads_gdf,
        dem_raw,
        transform,
        to_utm,
    )
    phu_luu_id = next(r["road_id"] for r in road_info["critical_roads"] if r["key"] == "phu_luu")
    rc_gdf, rc_details = build_rescue_centers(
        nodes, ways, roads_gdf, phu_luu_id, dem_raw, flood_levels, transform, to_utm, to_wgs
    )

    # Verify DBF attribute name length <= 10 chars across all shapefiles
    for name, gdf in (
        ("river.shp", water_info["river_gdf"]),
        ("roads.shp", roads_gdf),
        ("buildings.shp", buildings_gdf),
        ("rescue_centers.shp", rc_gdf),
    ):
        for col in gdf.columns:
            if col != "geometry":
                assert len(col) <= 10, f"DBF column '{col}' in {name} exceeds 10 characters!"

    # Write shapefiles (UTF-8 .cpg) and DEM ASCII + WKT1_ESRI .prj
    def _write_shp_safe(gdf: gpd.GeoDataFrame, path: Path) -> None:
        try:
            gdf.to_file(path, encoding="utf-8")
        except PermissionError:
            if path.exists():
                existing = gpd.read_file(path)
                if (
                    list(existing.columns) == list(gdf.columns)
                    and len(existing) == len(gdf)
                    and existing.drop(columns="geometry").equals(gdf.drop(columns="geometry"))
                    and all(a.equals_exact(b, 1e-3) for a, b in zip(existing.geometry, gdf.geometry))
                ):
                    print(f"  [GIS] {path.name} unchanged (read-locked by another process); keeping identical file.")
                    return
            raise

    _write_shp_safe(water_info["river_gdf"], GIS_RIVER_PATH)
    _write_shp_safe(roads_gdf, GIS_ROADS_PATH)
    _write_shp_safe(buildings_gdf, GIS_BUILDINGS_PATH)
    _write_shp_safe(rc_gdf, GIS_RESCUE_CENTERS_PATH)

    _write_esri_ascii_and_prj(dem_final, bounds, GIS_DEM_PATH, GIS_DEM_PRJ_PATH)
    _write_esri_ascii_and_prj(
        dem_raw, bounds, DEM_RAW_BACKUP_PATH, DEM_RAW_BACKUP_PATH.with_suffix(".prj")
    )

    preview_path = save_overview_preview(
        bounds,
        dem_final,
        river_carve_mask,
        water_info["river_gdf"],
        roads_gdf,
        buildings_gdf,
        rc_gdf,
        dem_info,
    )

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_version": "V2.1",
        "study_area": "Central downstream Perfume River (Dong Ba - Gia Hoi - Con Hen - Dap Da - Phu Hoi - Vy Da - Citadel), Hue City, Vietnam",
        "crs": CRS_UTM,
        "bbox_wgs84": BBOX_WGS84,
        "study_geodesic": water_info["study_geod"],
        "extent_utm_m": {
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "width_m": xmax - xmin,
            "height_m": ymax - ymin,
        },
        "licenses_and_attribution": {
            "notices": "licenses/README.md",
            "cdla_text": "licenses/CDLA-Permissive-2.0.txt",
            "osm": "© OpenStreetMap contributors, Open Database License (ODbL 1.0)",
            "microsoft_buildings": "Microsoft Global ML Building Footprints, Community Data License Agreement (CDLA-Permissive-2.0)",
            "fabdem": "FABDEM V1-2 (Hawker et al., 2022; University of Bristol), CC BY-NC-SA 4.0",
        },
        "water_qc": {
            "total_water_features": int(len(water_info["river_gdf"])),
            "connected_river_sources": int((water_info["river_gdf"]["is_source"] == 1).sum()),
            "isolated_water_bodies_ge_5000m2": int((water_info["river_gdf"]["is_source"] == 0).sum()),
            "con_hen_north_lat_deg": round(float(water_info["con_hen_wgs_bounds"][3]), 7),
            "con_hen_inside_bbox": bool(water_info["con_hen_wgs_bounds"][3] <= BBOX_WGS84["lat_max"]),
            "song_huong_con_hen_overlap_m2": round(float(water_info["island_huong_overlap_m2"]), 4),
        },
        "dem": dem_info,
        "roads": road_info,
        "buildings": bld_info,
        "rescue_centers": {
            "count": int(len(rc_gdf)),
            "total_capacity_people": int(rc_gdf["capacity"].sum()),
            "north_bank_count": int(sum(1 for d in rc_details if d["bank"] == "north")),
            "south_bank_count": int(sum(1 for d in rc_details if d["bank"] == "south")),
            "official_roster_disclaimer": (
                "Sáu điểm trú là công trình công cộng có vị trí thật trên OSM được chọn làm địa điểm giả lập "
                "trong mô hình nghiên cứu, không thay thế danh sách điểm sơ tán chính thức của chính quyền TP Huế."
            ),
            "details": rc_details,
        },
        "kim_long_alarm_levels_m": KIM_LONG_ALARM_LEVELS_M,
        "flood_curves": curves_summary,
        "official_bulletins_counts": bulletins_counts,
        "official_bulletins_note": (
            "Giờ phát theo bản tin gốc hoặc giờ đăng bài đương thời. Kênh truyền trong mô hình là giả định. "
            "Tin chưa đến hộ chưa được dùng. Khi cùng nhận nhiều bản tin, không dùng quan trắc cũ "
            "để thay thế số đo mới hơn của cùng trạm."
        ),
        "preview_image": str(preview_path.relative_to(GIS_METADATA_PATH.parent.parent.parent)),
    }
    GIS_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"  [WATER] {metadata['water_qc']['connected_river_sources']} rivers + "
        f"{metadata['water_qc']['isolated_water_bodies_ge_5000m2']} isolated water bodies; "
        f"Con Hen overlap={metadata['water_qc']['song_huong_con_hen_overlap_m2']} m2\n"
        f"  [ROADS] {road_info['segments_total']} segments ({road_info['bridge_segments']} bridges), "
        f"LCC=1, Con Hen isolated without Phu Luu={not road_info['con_hen_connected_without_phu_luu']}\n"
        f"  [BLD]   {bld_info['filtered_footprints_total']:,} footprints -> "
        f"{bld_info['clusters_50m_total']:,} clusters (Con Hen: {bld_info['con_hen_clusters']}), "
        f"area diff={bld_info['area_diff_m2']} m2\n"
        f"  [RC]    {len(rc_gdf)} centers (total capacity {int(rc_gdf['capacity'].sum()):,} people)\n"
        f"  [FIG]   {preview_path}\n"
        f"=== HUE GIS COMPLETE -> {GIS_METADATA_PATH} ==="
    )
    return metadata


def main() -> None:
    prepare_gis_hue()


if __name__ == "__main__":
    main()
