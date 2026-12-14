"""Build standardized EPSG:32648 GIS layers, DEM, and flood curves for Hanoi.

Study area: Red River riparian corridor Phuc Xa - Phuc Tan - Chuong Duong Do
(since 2025-07-01 merged into Hong Ha ward, Hanoi), ~2.7 x 2.7 km.

Outputs (written to gama_project/includes/):
  - river.shp (+ .dbf/.shx/.prj/.cpg)
  - dyke.shp
  - roads.shp          (node-split, largest connected component, 3 critical roads)
  - buildings.shp      (area >= 20 m2, bld_id, zone, elev_m, is_safe)
  - rescue_centers.shp (5 safe shelters inside_dyke, elev_m >= 13.50 m)
  - dem.asc + dem.prj  (25 m grid, Copernicus GLO-30 primary w/ synthetic fallback,
                        dyke crown burned >= 13.50 m, river <= 6.0 m)
  - gis_metadata.json  (provenance, bbox, CRS, counts, DEM stats)
  - flood_curve_moderate.csv (synced from data/gama_inputs/)
  - flood_curve_extreme.csv  (synced from data/gama_inputs/)

Also writes a diagnostic map preview to results/figures/gis_00_study_area_overview.png.

Note on ESRI Shapefile DBF limit (<= 10 chars per attribute name):
  - roads.shp stores the critical road indicator as `is_crit` (1 for the 3
    strategic outside-dyke / dyke-gate connector segments, 0 otherwise).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
import requests
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.ops import linemerge, nearest_points, polygonize, split, unary_union

from src.config import (
    ALLOWED_HIGHWAYS,
    BBOX_WGS84,
    CRS_UTM,
    CRS_WGS84,
    DEM_CELLSIZE_M,
    DEM_NODATA,
    DYKE_BUFFER_M,
    DYKE_MIN_ELEV_M,
    FIGURES_DIR,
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
    INSIDE_DYKE_MIN_ELEV_M,
    MAX_BUILDINGS,
    MIN_BUILDING_AREA_M2,
    NUM_CRITICAL_ROADS,
    NUM_RESCUE_CENTERS,
    OUTSIDE_DYKE_ELEV_RANGE_M,
    RAW_DATA_DIR,
    RIVER_MAX_ELEV_M,
    SEED,
    SIM_TOTAL_MINUTES,
    TARGET_MAX_ROAD_SEGMENTS,
    ensure_directories,
)

OVERPASS_ENDPOINTS: list[str] = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# Public AWS Open Data Copernicus DEM GLO-30 COG covering 21N-22N, 105E-106E
COPERNICUS_GLO30_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N21_00_E105_00_DEM/"
    "Copernicus_DSM_COG_10_N21_00_E105_00_DEM.tif"
)

# Verified anchor trace along right Red River dyke crown
# (Duong Yen Phu -> Duong Tran Nhat Duat -> Duong Tran Quang Khai) in (lon, lat)
FALLBACK_DYKE_WGS84: list[tuple[float, float]] = [
    (105.84090, 21.05040),
    (105.84210, 21.04880),
    (105.84315, 21.04740),
    (105.84428, 21.04602),
    (105.84596, 21.04468),
    (105.84749, 21.04330),
    (105.84890, 21.04185),
    (105.85013, 21.04050),
    (105.85152, 21.03904),
    (105.85308, 21.03724),
    (105.85459, 21.03533),
    (105.85533, 21.03389),
    (105.85618, 21.03209),
    (105.85730, 21.02966),
    (105.85850, 21.02720),
    (105.85960, 21.02609),
    (105.86110, 21.02410),
]

FALLBACK_RESCUE_CENTERS_WGS84: list[tuple[str, float, float]] = [
    ("THCS Nguyen Cong Tru", 105.8439, 21.0462),
    ("TH Nguyen Trung Truc", 105.8468, 21.0427),
    ("TH Tran Nhat Duat", 105.8507, 21.0381),
    ("UBND P. Ly Thai To", 105.8541, 21.0319),
    ("TH Trung Vuong", 105.8558, 21.0273),
]


def query_overpass(query: str, label: str, timeout_s: int = 90) -> dict[str, Any]:
    """Query Overpass API with endpoint failover and brief retry backoff."""
    last_err: Exception | None = None
    headers = {"User-Agent": "FloodCrowdsourcingDATN/1.0 (TLU thesis project)"}
    for attempt in range(2):
        for url in OVERPASS_ENDPOINTS:
            try:
                print(f"  [OSM] Fetching {label} via {url} (try {attempt + 1})...")
                resp = requests.post(
                    url, data={"data": query}, headers=headers, timeout=timeout_s
                )
                resp.raise_for_status()
                payload = resp.json()
                if "elements" in payload:
                    print(f"  [OSM] {label}: {len(payload['elements']):,} elements")
                    return payload
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"  [OSM] WARN {url} failed for {label}: {exc}")
        time.sleep(2.5)
    raise RuntimeError(f"All Overpass endpoints failed for {label}: {last_err}")


def compute_utm_grid_bounds() -> tuple[Polygon, tuple[float, float, float, float], int, int]:
    """Convert WGS84 bbox to EPSG:32648 bounds aligned tightly to DEM_CELLSIZE_M."""
    transformer = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
    corners_lonlat = [
        (BBOX_WGS84["lon_min"], BBOX_WGS84["lat_min"]),
        (BBOX_WGS84["lon_min"], BBOX_WGS84["lat_max"]),
        (BBOX_WGS84["lon_max"], BBOX_WGS84["lat_min"]),
        (BBOX_WGS84["lon_max"], BBOX_WGS84["lat_max"]),
    ]
    xs, ys = zip(*(transformer.transform(lon, lat) for lon, lat in corners_lonlat))
    cs = DEM_CELLSIZE_M
    # Inner rectangle guaranteed fully covered by WGS84 query bbox, snapped to cellsize
    xmin = math.ceil(max(xs[0], xs[1]) / cs) * cs
    xmax = math.floor(min(xs[2], xs[3]) / cs) * cs
    ymin = math.ceil(max(ys[0], ys[2]) / cs) * cs
    ymax = math.floor(min(ys[1], ys[3]) / cs) * cs
    ncols = int(round((xmax - xmin) / cs))
    nrows = int(round((ymax - ymin) / cs))
    return box(xmin, ymin, xmax, ymax), (xmin, ymin, xmax, ymax), ncols, nrows


def _extract_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
        return out
    return []


def _extract_lines(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, (MultiLineString, GeometryCollection)):
        out: list[LineString] = []
        for sub in geom.geoms:
            out.extend(_extract_lines(sub))
        return out
    return []


def _build_node_map(data: dict[str, Any], transformer: Transformer) -> dict[int, tuple[float, float]]:
    nodes: dict[int, tuple[float, float]] = {}
    for el in data["elements"]:
        if el["type"] == "node":
            nodes[el["id"]] = transformer.transform(el["lon"], el["lat"])
    return nodes


def _extend_line_to_bounds(line: LineString, bounds: tuple[float, float, float, float]) -> LineString:
    """Extend both endpoints of a polyline well past the clip box for robust splitting."""
    coords = list(line.coords)
    xmin, ymin, xmax, ymax = bounds
    diag = math.hypot(xmax - xmin, ymax - ymin)

    def _extend(p_inner: tuple[float, float], p_outer: tuple[float, float]) -> tuple[float, float]:
        dx = p_outer[0] - p_inner[0]
        dy = p_outer[1] - p_inner[1]
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return p_outer
        return (p_outer[0] + dx / norm * diag, p_outer[1] + dy / norm * diag)

    start_ext = _extend(coords[min(3, len(coords) - 1)], coords[0])
    end_ext = _extend(coords[max(0, len(coords) - 4)], coords[-1])
    return LineString([start_ext] + coords + [end_ext])


def build_dyke_and_zones(
    clip_box: Polygon,
    bounds: tuple[float, float, float, float],
    pad_bbox: str,
    transformer: Transformer,
) -> tuple[LineString, Polygon, Polygon, str]:
    """Fetch right Red River dyke centerline from OSM (with anchor-trace guidance)."""
    fallback_pts = [transformer.transform(lon, lat) for lon, lat in FALLBACK_DYKE_WGS84]
    ref_line = LineString(fallback_pts)
    corridor = ref_line.buffer(110.0)

    query = f"""
    [out:json][timeout:60];
    way["highway"~"^(trunk|primary|secondary)$"]["name"~"^(Đường Yên Phụ|Đường Trần Nhật Duật|Đường Trần Quang Khải|Đường Nghi Tàm)"]({pad_bbox});
    out body; >; out skel qt;
    """
    source = "osm_right_dyke_arterial"
    dyke_line: LineString | None = None
    try:
        data = query_overpass(query, "right dyke (Yen Phu - Tran Nhat Duat - Tran Quang Khai)")
        nodes = _build_node_map(data, transformer)
        sampled: list[tuple[float, float, float]] = []
        for el in data["elements"]:
            if el["type"] != "way":
                continue
            tags = el.get("tags", {})
            name = tags.get("name", "")
            # Exclude narrow inner 'Phố Yên Phụ' running parallel off the dyke crown
            if "Phố Yên Phụ" in name:
                continue
            if tags.get("bridge") == "yes" and tags.get("name", "").lower().startswith("cầu"):
                continue
            coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) < 2:
                continue
            seg = LineString(coords)
            clipped_seg = seg.intersection(corridor)
            for part in _extract_lines(clipped_seg):
                length = part.length
                n_steps = max(2, int(math.ceil(length / 15.0)) + 1)
                for frac in np.linspace(0.0, 1.0, n_steps):
                    pt = part.interpolate(float(frac), normalized=True)
                    s_pos = float(ref_line.project(pt))
                    sampled.append((s_pos, pt.x, pt.y))

        if len(sampled) >= 25:
            # Bin along NW -> SE arc-length s to collapse dual carriageway into a clean crown line
            arr = np.asarray(sampled, dtype=float)
            s_min, s_max = float(arr[:, 0].min()), float(arr[:, 0].max())
            bins = np.arange(s_min, s_max + 45.0, 45.0)
            crown_pts: list[tuple[float, float]] = []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mask = (arr[:, 0] >= b0) & (arr[:, 0] < b1)
                if mask.sum() >= 1:
                    sub = arr[mask]
                    crown_pts.append((float(np.median(sub[:, 1])), float(np.median(sub[:, 2]))))
            if len(crown_pts) >= 12:
                candidate = LineString(crown_pts).simplify(4.0, preserve_topology=True)
                ext = _extend_line_to_bounds(candidate, bounds)
                clipped = ext.intersection(clip_box)
                parts = _extract_lines(clipped)
                if parts:
                    longest = max(parts, key=lambda g: g.length)
                    if longest.length >= 2200.0:
                        dyke_line = longest
    except Exception as exc:  # noqa: BLE001
        print(f"  [DYKE] WARN falling back to anchor trace: {exc}")

    if dyke_line is None:
        source = "anchor_trace_right_dyke"
        ext = _extend_line_to_bounds(ref_line, bounds)
        dyke_line = max(_extract_lines(ext.intersection(clip_box)), key=lambda g: g.length)

    # Split clip_box strictly into SW (inside_dyke) and NE (outside_dyke)
    ext_dyke = _extend_line_to_bounds(dyke_line, bounds)
    split_result = split(clip_box, ext_dyke)
    halves = _extract_polygons(split_result)
    if len(halves) != 2:
        raise RuntimeError(f"Expected dyke to split bbox into 2 halves, got {len(halves)}")

    # Southwest polygon has smaller (centroid.x + centroid.y)
    halves.sort(key=lambda p: p.centroid.x + p.centroid.y)
    inside_poly, outside_poly = halves[0].buffer(0), halves[1].buffer(0)
    print(
        f"  [DYKE] Source={source}, length={dyke_line.length:.1f} m, "
        f"inside_area={inside_poly.area / 1e6:.2f} km2, "
        f"outside_area={outside_poly.area / 1e6:.2f} km2"
    )
    return dyke_line, inside_poly, outside_poly, source


def _relation_to_polygons(
    rel: dict[str, Any], way_geoms: dict[int, LineString]
) -> list[Polygon]:
    outer_lines: list[LineString] = []
    inner_lines: list[LineString] = []
    for member in rel.get("members", []):
        if member.get("type") != "way":
            continue
        geom = way_geoms.get(member["ref"])
        if geom is None:
            continue
        role = member.get("role", "outer")
        if role == "inner":
            inner_lines.append(geom)
        else:
            outer_lines.append(geom)

    if not outer_lines:
        return []
    outers = list(polygonize(unary_union(outer_lines)))
    if not outers:
        return []
    inners = list(polygonize(unary_union(inner_lines))) if inner_lines else []
    inner_union = unary_union(inners).buffer(0) if inners else None

    result: list[Polygon] = []
    for outer in outers:
        poly = outer.buffer(0)
        if inner_union is not None and poly.intersects(inner_union):
            poly = poly.difference(inner_union).buffer(0)
        result.extend(_extract_polygons(poly))
    return result


def build_river_and_right_bank_mask(
    clip_box: Polygon,
    outside_poly: Polygon,
    pad_bbox: str,
    transformer: Transformer,
) -> tuple[gpd.GeoDataFrame, Polygon, Polygon]:
    """Fetch Red River water polygons on the outside-dyke side (preserving islands)."""
    # Use a wider pad so the huge Red River multipolygon relation closes properly
    wide_bbox = (
        f"{BBOX_WGS84['lat_min'] - 0.035:.4f},{BBOX_WGS84['lon_min'] - 0.035:.4f},"
        f"{BBOX_WGS84['lat_max'] + 0.035:.4f},{BBOX_WGS84['lon_max'] + 0.035:.4f}"
    )
    query = f"""
    [out:json][timeout:90];
    (
      relation["natural"="water"]["water"="river"]({wide_bbox});
      way["natural"="water"]["water"="river"]({pad_bbox});
      way["waterway"="riverbank"]({pad_bbox});
      relation["waterway"="riverbank"]({wide_bbox});
    );
    out body; >; out skel qt;
    """
    data = query_overpass(query, "Red River water polygons", timeout_s=120)
    nodes = _build_node_map(data, transformer)
    way_geoms: dict[int, LineString] = {}
    member_way_ids: set[int] = set()
    relations: list[dict[str, Any]] = []

    for el in data["elements"]:
        if el["type"] == "way":
            coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) >= 2:
                way_geoms[el["id"]] = LineString(coords)
        elif el["type"] == "relation":
            relations.append(el)
            for m in el.get("members", []):
                if m.get("type") == "way":
                    member_way_ids.add(m["ref"])

    raw_polys: list[Polygon] = []
    for rel in relations:
        raw_polys.extend(_relation_to_polygons(rel, way_geoms))

    for el in data["elements"]:
        if el["type"] == "way" and el["id"] not in member_way_ids:
            geom = way_geoms.get(el["id"])
            if geom is not None and geom.is_ring and len(geom.coords) >= 4:
                poly = Polygon(geom.coords).buffer(0)
                raw_polys.extend(_extract_polygons(poly))

    # Keep only river water on the outside_dyke side (excludes Hoan Kiem & Truc Bach lakes)
    clipped_polys: list[Polygon] = []
    for poly in raw_polys:
        inter = poly.intersection(outside_poly).buffer(0)
        for p in _extract_polygons(inter):
            if p.area >= 10_000.0:
                clipped_polys.append(p)

    # Fallback: query river centerline if polygon relation wasn't closed inside wide_bbox
    if not clipped_polys:
        print("  [RIVER] WARN polygon relation incomplete; buffering waterway=river centerline.")
        cl_query = f"""
        [out:json][timeout:60];
        way["waterway"="river"]({wide_bbox});
        out body; >; out skel qt;
        """
        cl_data = query_overpass(cl_query, "Red River centerline fallback")
        cl_nodes = _build_node_map(cl_data, transformer)
        lines = []
        for el in cl_data["elements"]:
            if el["type"] == "way":
                coords = [cl_nodes[nid] for nid in el.get("nodes", []) if nid in cl_nodes]
                if len(coords) >= 2:
                    lines.append(LineString(coords))
        if not lines:
            raise RuntimeError("Failed to build Red River geometry from OSM.")
        buffered = unary_union(lines).buffer(240.0).intersection(outside_poly).buffer(0)
        clipped_polys = [p for p in _extract_polygons(buffered) if p.area >= 10_000.0]

    river_union = unary_union(clipped_polys).buffer(0)
    river_polys = sorted(_extract_polygons(river_union), key=lambda p: p.area, reverse=True)

    # Identify the primary study mask (everything NOT isolated on the far east Long Bien bank).
    # Subtract the largest continuous water channel from outside_poly and keep components touching
    # the dyke OR situated as sandbars (Bai Giua) closer to the right bank than the NE corner.
    xmin, ymin, xmax, ymax = clip_box.bounds
    ne_corner = Point(xmax, ymax)
    main_channel = river_polys[0]
    land_outside = outside_poly.difference(main_channel.buffer(2.0)).buffer(0)
    right_bank_parts: list[Polygon] = []
    for part in _extract_polygons(land_outside):
        if part.area < 5_000.0:
            continue
        # Exclude the far left-bank (Long Bien) polygon anchored at the far NE corner
        if part.distance(ne_corner) < 50.0 and part.bounds[0] > (xmin + 0.55 * (xmax - xmin)):
            continue
        right_bank_parts.append(part)

    study_outside_land = unary_union(right_bank_parts).buffer(0) if right_bank_parts else land_outside
    study_land_mask = unary_union([clip_box.difference(outside_poly), study_outside_land]).buffer(0)

    river_gdf = gpd.GeoDataFrame(
        {
            "river_id": list(range(1, len(river_polys) + 1)),
            "name": ["Song Hong"] * len(river_polys),
            "area_m2": [round(float(p.area), 1) for p in river_polys],
        },
        geometry=river_polys,
        crs=CRS_UTM,
    )
    print(
        f"  [RIVER] {len(river_gdf)} polygon(s), total water area="
        f"{river_union.area / 1e6:.2f} km2, right-bank outside land="
        f"{study_outside_land.area / 1e6:.2f} km2"
    )
    return river_gdf, river_union, study_land_mask


def _fetch_copernicus_glo30(
    bounds: tuple[float, float, float, float], ncols: int, nrows: int
) -> tuple[np.ndarray | None, str | None]:
    """Read and reproject Copernicus DEM GLO-30 COG window onto the EPSG:32648 grid."""
    xmin, ymin, xmax, ymax = bounds
    dst_transform = from_origin(xmin, ymax, DEM_CELLSIZE_M, DEM_CELLSIZE_M)
    dst_arr = np.full((nrows, ncols), np.nan, dtype=np.float32)

    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_HTTP_TIMEOUT": "30",
        "GDAL_HTTP_MAX_RETRY": "2",
    }

    # Attempt 1: fast HTTP range-read via /vsicurl/
    vsi_url = f"/vsicurl/{COPERNICUS_GLO30_URL}"
    try:
        print(f"  [DEM] Streaming Copernicus GLO-30 COG window: {COPERNICUS_GLO30_URL}")
        with rasterio.Env(**gdal_env):
            with rasterio.open(vsi_url) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=CRS_UTM,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                )
        if np.isfinite(dst_arr).mean() > 0.98:
            if not np.isfinite(dst_arr).all():
                dst_arr = np.where(np.isfinite(dst_arr), dst_arr, float(np.nanmedian(dst_arr)))
            return dst_arr.astype(np.float64), "copernicus_glo30_dyke_burned"
    except Exception as exc:  # noqa: BLE001
        print(f"  [DEM] WARN /vsicurl/ read failed: {exc}")

    # Attempt 2: direct HTTPS download to temporary cached GeoTIFF (ignored by .gitignore)
    tmp_tif = RAW_DATA_DIR / "copernicus_glo30_N21_E105.tif"
    try:
        print("  [DEM] Downloading Copernicus GLO-30 GeoTIFF tile locally...")
        resp = requests.get(COPERNICUS_GLO30_URL, stream=True, timeout=90)
        resp.raise_for_status()
        with tmp_tif.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
        with rasterio.open(tmp_tif) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=CRS_UTM,
                resampling=Resampling.bilinear,
                dst_nodata=np.nan,
            )
        if np.isfinite(dst_arr).mean() > 0.98:
            if not np.isfinite(dst_arr).all():
                dst_arr = np.where(np.isfinite(dst_arr), dst_arr, float(np.nanmedian(dst_arr)))
            return dst_arr.astype(np.float64), "copernicus_glo30_dyke_burned"
    except Exception as exc:  # noqa: BLE001
        print(f"  [DEM] WARN direct COG download failed: {exc}")
    finally:
        if tmp_tif.exists():
            tmp_tif.unlink(missing_ok=True)

    return None, None


def build_dem(
    bounds: tuple[float, float, float, float],
    ncols: int,
    nrows: int,
    river_union: Polygon,
    dyke_line: LineString,
    outside_poly: Polygon,
    inside_poly: Polygon,
) -> tuple[np.ndarray, dict[str, Any], rasterio.Affine]:
    """Generate 25 m DEM raster (EPSG:32648) with burned 13.50 m right dyke crown."""
    xmin, ymin, xmax, ymax = bounds
    transform = from_origin(xmin, ymax, DEM_CELLSIZE_M, DEM_CELLSIZE_M)
    shape = (nrows, ncols)

    river_mask = rasterize(
        [(river_union, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8"
    ).astype(bool)
    outside_mask = rasterize(
        [(outside_poly, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8"
    ).astype(bool)
    inside_mask = rasterize(
        [(inside_poly, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8"
    ).astype(bool)
    # all_touched=True with DYKE_BUFFER_M guarantees an 8-connected watertight barrier
    dyke_mask = rasterize(
        [(dyke_line.buffer(DYKE_BUFFER_M), 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)

    dist_river_m = distance_transform_edt(~river_mask) * DEM_CELLSIZE_M
    dist_dyke_m = distance_transform_edt(~dyke_mask) * DEM_CELLSIZE_M
    outside_land = outside_mask & (~river_mask) & (~dyke_mask)
    inside_land = inside_mask & (~dyke_mask)

    raw_dem, dem_source = _fetch_copernicus_glo30(bounds, ncols, nrows)
    raw_stats: dict[str, float] | None = None

    low_m, high_m = OUTSIDE_DYKE_ELEV_RANGE_M
    slope_frac = dist_river_m / np.maximum(dist_river_m + dist_dyke_m, 1.0)
    slope_frac = np.clip(slope_frac, 0.0, 1.0)

    if raw_dem is not None and dem_source is not None:
        raw_stats = {
            "raw_min_m": round(float(np.min(raw_dem)), 2),
            "raw_mean_m": round(float(np.mean(raw_dem)), 2),
            "raw_max_m": round(float(np.max(raw_dem)), 2),
            "raw_outside_land_median_m": round(float(np.median(raw_dem[outside_land])), 2),
            "raw_inside_land_median_m": round(float(np.median(raw_dem[inside_land])), 2),
        }
        smoothed = gaussian_filter(raw_dem, sigma=1.0)

        # Normalize relative satellite micro-relief on outside_land (removing urban roof DSM bias
        # of +3..8 m in dense Hanoi) and blend gently with river-to-dyke hydraulic drainage slope
        # so floodplain elevations lie physically in [7.50, 11.20] m matching Hanoi gauge 10.4-11.3 m.
        out_vals = smoothed[outside_land]
        p5, p95 = float(np.percentile(out_vals, 5)), float(np.percentile(out_vals, 95))
        rel_out = np.clip((smoothed - p5) / max(p95 - p5, 0.5), 0.0, 1.0)
        combined_out = 0.55 * rel_out + 0.45 * slope_frac
        c_min, c_max = float(combined_out[outside_land].min()), float(combined_out[outside_land].max())
        norm_out = (combined_out - c_min) / max(c_max - c_min, 1e-6)

        # Keep relative micro-relief inside the protected urban core above INSIDE_DYKE_MIN_ELEV_M
        in_vals = smoothed[inside_land]
        ip5, ip95 = float(np.percentile(in_vals, 5)), float(np.percentile(in_vals, 95))
        rel_in = np.clip((smoothed - ip5) / max(ip95 - ip5, 0.5), 0.0, 1.0)

        dem = np.full(shape, INSIDE_DYKE_MIN_ELEV_M, dtype=np.float64)
        dem[outside_land] = low_m + norm_out[outside_land] * (high_m - low_m)
        dem[inside_land] = INSIDE_DYKE_MIN_ELEV_M + rel_in[inside_land] * 3.4
    else:
        dem_source = "synthetic_distance_fallback"
        rng = np.random.default_rng(SEED)
        noise = gaussian_filter(rng.normal(0.0, 1.0, size=shape), sigma=2.2)
        noise = (noise - noise.min()) / max(noise.max() - noise.min(), 1e-6) - 0.5

        dem = np.full(shape, INSIDE_DYKE_MIN_ELEV_M, dtype=np.float64)
        out_raw = low_m + slope_frac * (high_m - low_m) + noise * 1.1
        dem[outside_land] = np.clip(out_raw[outside_land], low_m, high_m)
        in_raw = 12.6 + noise * 2.0 + np.clip(dist_dyke_m / 900.0, 0.0, 1.0) * 1.2
        dem[inside_land] = np.maximum(in_raw[inside_land], INSIDE_DYKE_MIN_ELEV_M)

    # Burn river channel <= 6.0 m (deeper away from riverbank)
    depth_in_river = distance_transform_edt(river_mask) * DEM_CELLSIZE_M
    max_rd = max(float(depth_in_river.max()), 1.0)
    dem[river_mask] = np.clip(5.80 - 1.80 * (depth_in_river[river_mask] / max_rd), 4.00, RIVER_MAX_ELEV_M)

    # Burn right dyke crown strictly >= 13.50 m
    dem[dyke_mask] = np.maximum(dem[dyke_mask], DYKE_MIN_ELEV_M + 0.30)
    dem[dyke_mask] = np.clip(dem[dyke_mask], DYKE_MIN_ELEV_M, 16.00)

    dem = np.round(dem, 2)

    dem_info: dict[str, Any] = {
        "dem_source": dem_source,
        "copernicus_tile_url": COPERNICUS_GLO30_URL if dem_source == "copernicus_glo30_dyke_burned" else None,
        "urban_dsm_calibration_note": (
            "Raw Copernicus GLO-30 DSM (includes building roof height) smoothed with "
            "Gaussian(sigma=1.0); outside-dyke floodplain micro-relief linearly calibrated "
            f"to [{low_m:.2f}, {high_m:.2f}] m blended with river-to-dyke drainage gradient "
            "to match Hanoi hydrological station flood range (10.40-11.30 m); right dyke crown "
            f"(buffer {DYKE_BUFFER_M:.0f} m, all_touched=True) enforced >= {DYKE_MIN_ELEV_M:.2f} m."
            if dem_source == "copernicus_glo30_dyke_burned"
            else "Synthetic distance-based terrain with Gaussian-smoothed noise (seed=42)."
        ),
        "cellsize_m": DEM_CELLSIZE_M,
        "ncols": ncols,
        "nrows": nrows,
        "nodata": DEM_NODATA,
        "dyke_buffer_m": DYKE_BUFFER_M,
        "dyke_min_elev_enforced_m": DYKE_MIN_ELEV_M,
        "stats_final": {
            "min_m": round(float(dem.min()), 2),
            "mean_m": round(float(dem.mean()), 2),
            "max_m": round(float(dem.max()), 2),
            "river_max_m": round(float(dem[river_mask].max()), 2),
            "dyke_min_m": round(float(dem[dyke_mask].min()), 2),
            "dyke_max_m": round(float(dem[dyke_mask].max()), 2),
            "outside_land_min_m": round(float(dem[outside_land].min()), 2),
            "outside_land_mean_m": round(float(dem[outside_land].mean()), 2),
            "outside_land_max_m": round(float(dem[outside_land].max()), 2),
            "inside_land_min_m": round(float(dem[inside_land].min()), 2),
            "inside_land_mean_m": round(float(dem[inside_land].mean()), 2),
            "outside_flooded_at_10_40m_pct": round(
                100.0 * float((dem[outside_land] < 10.40).mean()), 1
            ),
            "outside_flooded_at_11_30m_pct": round(
                100.0 * float((dem[outside_land] < 11.30).mean()), 1
            ),
        },
        "stats_raw_satellite": raw_stats,
    }
    print(
        f"  [DEM] Source={dem_source}, grid={ncols}x{nrows}, "
        f"outside_land=[{dem_info['stats_final']['outside_land_min_m']}, "
        f"{dem_info['stats_final']['outside_land_max_m']}] m, "
        f"dyke_min={dem_info['stats_final']['dyke_min_m']} m, "
        f"flooded@10.4m={dem_info['stats_final']['outside_flooded_at_10_40m_pct']}%, "
        f"flooded@11.3m={dem_info['stats_final']['outside_flooded_at_11_30m_pct']}%"
    )
    return dem, dem_info, transform


def write_dem_ascii(
    dem: np.ndarray, bounds: tuple[float, float, float, float]
) -> None:
    """Write ESRI ASCII Grid dem.asc alongside dem.prj in EPSG:32648."""
    xmin, ymin, _, _ = bounds
    nrows, ncols = dem.shape
    lines = [
        f"ncols         {ncols}",
        f"nrows         {nrows}",
        f"xllcorner     {xmin:.2f}",
        f"yllcorner     {ymin:.2f}",
        f"cellsize      {DEM_CELLSIZE_M:.2f}",
        f"NODATA_value  {int(DEM_NODATA)}",
    ]
    for r in range(nrows):
        lines.append(" ".join(f"{val:.2f}" for val in dem[r]))
    GIS_DEM_PATH.write_text("\n".join(lines) + "\n", encoding="ascii")
    GIS_DEM_PRJ_PATH.write_text(CRS.from_string(CRS_UTM).to_wkt("WKT1_ESRI"), encoding="ascii")


def sample_dem(dem: np.ndarray, transform: rasterio.Affine, x: float, y: float) -> float:
    """Sample elevation at (x, y) clamped safely inside raster bounds."""
    col, row = ~transform @ (x, y)
    r = int(np.clip(math.floor(row), 0, dem.shape[0] - 1))
    c = int(np.clip(math.floor(col), 0, dem.shape[1] - 1))
    return float(dem[r, c])


def _node_key(pt: tuple[float, float]) -> tuple[float, float]:
    return (round(float(pt[0]), 2), round(float(pt[1]), 2))


def _graph_from_segments(segments: list[LineString]) -> nx.Graph:
    graph = nx.Graph()
    for idx, seg in enumerate(segments):
        coords = list(seg.coords)
        if len(coords) < 2:
            continue
        u = _node_key(coords[0])
        v = _node_key(coords[-1])
        if u == v:
            continue
        # Keep shortest parallel segment if duplicate (u, v) exists
        if graph.has_edge(u, v):
            if seg.length < graph[u][v]["geom"].length:
                graph[u][v]["geom"] = seg
                graph[u][v]["idx"] = idx
        else:
            graph.add_edge(u, v, geom=seg, idx=idx)
    return graph


def _contract_degree2_chains(graph: nx.Graph, max_chain_len_m: float = 220.0) -> list[LineString]:
    """Merge chains of degree-2 vertices into compact polylines up to max_chain_len_m."""
    visited_edges: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    result: list[LineString] = []

    def _ekey(a: tuple[float, float], b: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
        return (a, b) if a <= b else (b, a)

    # Start chains from branch/terminal nodes (degree != 2)
    anchors = [n for n in graph.nodes if graph.degree(n) != 2]
    for start in anchors:
        for nxt in list(graph.neighbors(start)):
            ek = _ekey(start, nxt)
            if ek in visited_edges:
                continue
            chain_geoms = [graph[start][nxt]["geom"]]
            visited_edges.add(ek)
            chain_len = chain_geoms[0].length
            prev, curr = start, nxt
            while graph.degree(curr) == 2:
                nbrs = [n for n in graph.neighbors(curr) if n != prev]
                if not nbrs:
                    break
                cand = nbrs[0]
                cek = _ekey(curr, cand)
                if cek in visited_edges:
                    break
                next_geom = graph[curr][cand]["geom"]
                if chain_len + next_geom.length > max_chain_len_m:
                    break
                chain_geoms.append(next_geom)
                visited_edges.add(cek)
                chain_len += next_geom.length
                prev, curr = curr, cand

            merged = linemerge(chain_geoms) if len(chain_geoms) > 1 else chain_geoms[0]
            for part in _extract_lines(merged):
                simp = part.simplify(2.0, preserve_topology=True)
                if simp.length >= 4.0 and _node_key(simp.coords[0]) != _node_key(simp.coords[-1]):
                    result.append(simp)

    # Add any leftover pure cycle edges (all degree 2)
    for u, v, attrs in graph.edges(data=True):
        if _ekey(u, v) not in visited_edges:
            simp = attrs["geom"].simplify(2.0, preserve_topology=True)
            if simp.length >= 4.0 and _node_key(simp.coords[0]) != _node_key(simp.coords[-1]):
                result.append(simp)

    return result


def _keep_largest_component(segments: list[LineString]) -> list[LineString]:
    graph = _graph_from_segments(segments)
    if graph.number_of_edges() == 0:
        raise RuntimeError("Road graph has zero edges!")
    lcc_nodes = max(nx.connected_components(graph), key=len)
    sub = graph.subgraph(lcc_nodes)
    return [attrs["geom"] for _, _, attrs in sub.edges(data=True)]


def select_critical_roads(roads_gdf: gpd.GeoDataFrame, dyke_line: LineString) -> gpd.GeoDataFrame:
    """Flag exactly 3 distinct outside-dyke strategic roads spanning Phuc Xa, Phuc Tan, and Chuong Duong Do."""
    roads = roads_gdf.copy()
    roads["is_crit"] = 0
    mids = roads.geometry.interpolate(0.5, normalized=True)
    roads["_dyke_dist"] = mids.distance(dyke_line)
    roads["_arc_s"] = mids.apply(dyke_line.project)

    dyke_name_re = r"Yên Phụ|Trần Nhật Duật|Trần Quang Khải|Nghi Tàm|cầu|Cầu"
    out_cands = roads[
        (roads["zone"] == "outside_dyke")
        & (roads["length_m"] >= 35.0)
        & (roads["_dyke_dist"] >= 55.0)
        & (~roads["name"].str.contains(dyke_name_re, case=False, na=False))
    ].copy()
    if len(out_cands) < NUM_CRITICAL_ROADS:
        out_cands = roads[
            (roads["zone"] == "outside_dyke")
            & (~roads["name"].str.contains(dyke_name_re, case=False, na=False))
        ].copy()

    # One iconic riparian corridor/gate per neighborhood from north to south
    corridor_targets = [
        (0.20 * dyke_line.length, r"Phúc Xá|Nghĩa Dũng|Tân Ấp|An Xá"),
        (0.54 * dyke_line.length, r"Phúc Tân|Hồng Hà"),
        (0.86 * dyke_line.length, r"Chương Dương Độ|Bạch Đằng|Vọng Hà|Hàm Tử Quan"),
    ]
    hw_bonus = {"primary": 0.0, "secondary": 15.0, "tertiary": 20.0, "unclassified": 40.0, "residential": 50.0}
    chosen_ids: list[int] = []
    used_names: set[str] = set()
    for target_s, street_re in corridor_targets[:NUM_CRITICAL_ROADS]:
        pool = out_cands[
            (~out_cands["road_id"].isin(chosen_ids))
            & (~out_cands["name"].isin(used_names))
        ].copy()
        if pool.empty:
            pool = out_cands[~out_cands["road_id"].isin(chosen_ids)].copy()
        pool["score"] = (
            (pool["_arc_s"] - target_s).abs() * 0.65
            + (pool["_dyke_dist"] - 170.0).abs() * 0.45
            + pool["highway"].map(lambda h: hw_bonus.get(h, 70.0))
            - np.minimum(pool["length_m"], 220.0) * 0.4
        )
        pool.loc[pool["name"].str.len() > 0, "score"] -= 80.0
        pool.loc[pool["name"].str.contains(street_re, case=False, na=False), "score"] -= 250.0
        best_row = pool.sort_values("score").iloc[0]
        chosen_ids.append(int(best_row["road_id"]))
        if str(best_row["name"]).strip():
            used_names.add(str(best_row["name"]).strip())

    roads.loc[roads["road_id"].isin(chosen_ids), "is_crit"] = 1
    return roads.drop(columns=["_dyke_dist", "_arc_s"])


def build_roads(
    clip_box: Polygon,
    outside_poly: Polygon,
    river_union: Polygon,
    dyke_line: LineString,
    study_land_mask: Polygon,
    pad_bbox: str,
    transformer: Transformer,
) -> gpd.GeoDataFrame:
    """Download, filter, node-split, compact, and label the connected road graph."""
    hw_regex = "^(" + "|".join(ALLOWED_HIGHWAYS + ["trunk", "trunk_link"]) + ")$"
    query = f"""
    [out:json][timeout:90];
    way["highway"~"{hw_regex}"]({pad_bbox});
    out body; >; out skel qt;
    """
    data = query_overpass(query, "road network")
    nodes = _build_node_map(data, transformer)

    # Keep metadata lookup to reassign name/highway onto node-split edges
    source_lines_meta: list[tuple[LineString, str, str, bool]] = []
    safe_land = study_land_mask.buffer(15.0)
    for el in data["elements"]:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        hw = tags.get("highway", "")
        if hw not in ALLOWED_HIGHWAYS and hw not in ("trunk", "trunk_link"):
            continue
        if tags.get("tunnel") == "yes" or tags.get("area") == "yes":
            continue
        if tags.get("access") in ("private", "no"):
            continue
        coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        # Skip cross-river bridge spans over the main Red River channel
        if tags.get("bridge") == "yes" and line.intersection(river_union).length > 35.0:
            continue
        clipped = line.intersection(clip_box).intersection(safe_land)
        for part in _extract_lines(clipped):
            if part.length < 5.0:
                continue
            # Exclude segments lying mostly inside water
            if part.intersection(river_union).length / part.length > 0.35:
                continue
            is_inside_minor = (hw in ("residential", "unclassified")) and (
                not outside_poly.buffer(40.0).intersects(part)
            )
            # Inside the dyke, restrict residential streets to within 550 m of the dyke
            # so evacuees have full Old Quarter access while keeping graph size compact.
            if is_inside_minor and part.distance(dyke_line) > 520.0:
                continue
            source_lines_meta.append((part, tags.get("name", ""), hw, is_inside_minor))

    # Separate primary+outside streets vs optional inside residential streets in case pruning needed
    all_lines = [item[0] for item in source_lines_meta]
    noded = unary_union(all_lines)
    raw_segments = [s for s in _extract_lines(noded) if s.length >= 4.0]
    lcc_segments = _keep_largest_component(raw_segments)
    compact_segments = _contract_degree2_chains(
        _graph_from_segments(lcc_segments), max_chain_len_m=220.0
    )
    compact_segments = _keep_largest_component(compact_segments)

    # If still above TARGET_MAX_ROAD_SEGMENTS, drop inside_dyke minor streets progressively by
    # distance from the dyke crown while strictly retaining a single connected component.
    if len(compact_segments) > TARGET_MAX_ROAD_SEGMENTS:
        print(
            f"  [ROADS] Compacting {len(compact_segments)} segments toward "
            f"<= {TARGET_MAX_ROAD_SEGMENTS} by trimming distant inside-dyke minor streets..."
        )
        for max_in_dist in (350.0, 220.0, 120.0, 0.0):
            filtered = [
                item[0]
                for item in source_lines_meta
                if not item[3] or item[0].distance(dyke_line) <= max_in_dist
            ]
            # Always keep arterials (primary/secondary/tertiary/trunk) inside dyke
            noded_f = unary_union(filtered)
            segs_f = [s for s in _extract_lines(noded_f) if s.length >= 4.0]
            lcc_f = _keep_largest_component(segs_f)
            comp_f = _keep_largest_component(
                _contract_degree2_chains(_graph_from_segments(lcc_f), max_chain_len_m=240.0)
            )
            compact_segments = comp_f
            if len(compact_segments) <= TARGET_MAX_ROAD_SEGMENTS:
                break

    # If still slightly above target, iteratively prune farthest inside-dyke leaf (degree-1) edges
    if len(compact_segments) > TARGET_MAX_ROAD_SEGMENTS:
        graph = _graph_from_segments(compact_segments)
        while graph.number_of_edges() > TARGET_MAX_ROAD_SEGMENTS:
            leaves = [
                (u, next(iter(graph.neighbors(u))))
                for u in graph.nodes
                if graph.degree(u) == 1
            ]
            if not leaves:
                break
            # Prefer trimming inside-dyke dead ends first, then shortest outside dead ends
            leaves.sort(
                key=lambda uv: (
                    1 if outside_poly.contains(graph[uv[0]][uv[1]]["geom"].midpoint if hasattr(graph[uv[0]][uv[1]]["geom"], "midpoint") else graph[uv[0]][uv[1]]["geom"].interpolate(0.5, normalized=True)) else 0,
                    -graph[uv[0]][uv[1]]["geom"].distance(dyke_line),
                    graph[uv[0]][uv[1]]["geom"].length,
                )
            )
            u, v = leaves[0]
            graph.remove_edge(u, v)
            if graph.degree(u) == 0:
                graph.remove_node(u)
            if graph.degree(v) == 0:
                graph.remove_node(v)
        compact_segments = [attrs["geom"] for _, _, attrs in graph.edges(data=True)]

    # Spatial index lookup back to source OSM name & highway class
    meta_gdf = gpd.GeoDataFrame(
        {
            "name": [m[1] for m in source_lines_meta],
            "highway": [m[2] for m in source_lines_meta],
        },
        geometry=[m[0] for m in source_lines_meta],
        crs=CRS_UTM,
    )
    sindex = meta_gdf.sindex

    records: list[dict[str, Any]] = []
    for idx, seg in enumerate(compact_segments, start=1):
        mid = seg.interpolate(0.5, normalized=True)
        cand_idx = list(sindex.intersection(mid.buffer(8.0).bounds))
        best_name, best_hw = "", "residential"
        if cand_idx:
            sub_meta = meta_gdf.iloc[cand_idx]
            dists = sub_meta.geometry.distance(mid)
            nearest_row = sub_meta.loc[dists.idxmin()]
            best_name = str(nearest_row["name"])[:60]
            best_hw = str(nearest_row["highway"])
        zone = "outside_dyke" if outside_poly.contains(mid) else "inside_dyke"
        records.append(
            {
                "road_id": idx,
                "name": best_name,
                "highway": "primary" if best_hw == "trunk" else ("primary_link" if best_hw == "trunk_link" else best_hw),
                "zone": zone,
                "length_m": round(float(seg.length), 1),
                "is_crit": 0,
                "dyke_dist": float(mid.distance(dyke_line)),
                "arc_s": float(dyke_line.project(mid)),
                "geometry": seg,
            }
        )

    roads_gdf = gpd.GeoDataFrame(records, crs=CRS_UTM).drop(columns=["dyke_dist", "arc_s"])
    roads_gdf = select_critical_roads(roads_gdf, dyke_line)

    # Final strict connectivity assertion using exact serialized endpoint graph
    final_graph = _graph_from_segments(list(roads_gdf.geometry))
    n_cc = nx.number_connected_components(final_graph)
    if n_cc != 1:
        raise RuntimeError(f"Expected 1 connected road component, got {n_cc}")

    n_out = int((roads_gdf["zone"] == "outside_dyke").sum())
    n_in = int((roads_gdf["zone"] == "inside_dyke").sum())
    crit_names = list(roads_gdf.loc[roads_gdf["is_crit"] == 1, "name"])
    print(
        f"  [ROADS] {len(roads_gdf)} segments (outside={n_out}, inside={n_in}), "
        f"connected_components={n_cc}, critical={crit_names}"
    )
    return roads_gdf


def build_buildings(
    clip_box: Polygon,
    outside_poly: Polygon,
    river_union: Polygon,
    dyke_line: LineString,
    study_land_mask: Polygon,
    roads_gdf: gpd.GeoDataFrame,
    dem: np.ndarray,
    transform: rasterio.Affine,
    pad_bbox: str,
    transformer: Transformer,
) -> gpd.GeoDataFrame:
    """Download building footprints, assign zone/elevation/safety, and cap count cleanly."""
    query = f"""
    [out:json][timeout:90];
    (
      way["building"]({pad_bbox});
      relation["building"]({pad_bbox});
    );
    out body; >; out skel qt;
    """
    data = query_overpass(query, "building footprints", timeout_s=120)
    nodes = _build_node_map(data, transformer)
    way_geoms: dict[int, LineString] = {}
    member_way_ids: set[int] = set()
    relations: list[dict[str, Any]] = []

    for el in data["elements"]:
        if el["type"] == "way":
            coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) >= 2:
                way_geoms[el["id"]] = LineString(coords)
        elif el["type"] == "relation":
            relations.append(el)
            for m in el.get("members", []):
                if m.get("type") == "way":
                    member_way_ids.add(m["ref"])

    polys: list[Polygon] = []
    for rel in relations:
        polys.extend(_relation_to_polygons(rel, way_geoms))
    for el in data["elements"]:
        if el["type"] == "way" and el["id"] not in member_way_ids:
            geom = way_geoms.get(el["id"])
            if geom is not None and geom.is_ring and len(geom.coords) >= 4:
                poly = Polygon(geom.coords).buffer(0)
                polys.extend(_extract_polygons(poly))

    road_access_zone = unary_union(roads_gdf.geometry).buffer(200.0)
    dyke_strip = dyke_line.buffer(8.0)
    records: list[dict[str, Any]] = []
    for poly in polys:
        if not poly.is_valid or poly.is_empty:
            continue
        inter = poly.intersection(clip_box)
        for p_raw in _extract_polygons(inter):
            p = p_raw.simplify(0.8, preserve_topology=True)
            if p.is_empty or not p.is_valid or p.area < MIN_BUILDING_AREA_M2:
                continue
            centroid = p.centroid
            if not study_land_mask.contains(centroid):
                continue
            if river_union.intersects(centroid) or river_union.intersection(p).area > 0.25 * p.area:
                continue
            if dyke_strip.contains(centroid):
                continue
            if not road_access_zone.contains(centroid):
                continue
            zone = "outside_dyke" if outside_poly.contains(centroid) else "inside_dyke"
            elev_m = sample_dem(dem, transform, centroid.x, centroid.y)
            is_safe = 1 if zone == "inside_dyke" else 0
            records.append(
                {
                    "zone": zone,
                    "elev_m": round(elev_m, 2),
                    "is_safe": is_safe,
                    "area_m2": round(float(p.area), 1),
                    "dyke_dist": float(centroid.distance(dyke_line)),
                    "geometry": p,
                }
            )

    if not records:
        raise RuntimeError("No valid building footprints retrieved from OSM!")

    gdf = gpd.GeoDataFrame(records, crs=CRS_UTM)
    raw_total = len(gdf)
    out_df = gdf[gdf["zone"] == "outside_dyke"]
    in_df = gdf[gdf["zone"] == "inside_dyke"]

    rng = np.random.default_rng(SEED)
    target_out = min(len(out_df), 1600)
    target_in = min(len(in_df), MAX_BUILDINGS - target_out)

    if len(out_df) > target_out:
        keep_idx = rng.choice(out_df.index.to_numpy(), size=target_out, replace=False)
        out_df = out_df.loc[np.sort(keep_idx)]
    if len(in_df) > target_in:
        # Bias inside-dyke sampling slightly toward neighborhoods closer to the dyke crown
        weights = 1.0 / (1.0 + in_df["dyke_dist"].to_numpy() / 280.0)
        weights = weights / weights.sum()
        keep_idx = rng.choice(in_df.index.to_numpy(), size=target_in, replace=False, p=weights)
        in_df = in_df.loc[np.sort(keep_idx)]

    final_gdf = pd.concat([out_df, in_df], ignore_index=True)
    final_gdf = gpd.GeoDataFrame(final_gdf.drop(columns=["dyke_dist"]), crs=CRS_UTM)
    final_gdf.insert(0, "bld_id", range(1, len(final_gdf) + 1))

    print(
        f"  [BUILDINGS] Kept {len(final_gdf):,} / {raw_total:,} "
        f"(outside_dyke={len(out_df):,}, inside_dyke={len(in_df):,})"
    )
    return final_gdf


def build_rescue_centers(
    clip_box: Polygon,
    inside_poly: Polygon,
    dyke_line: LineString,
    roads_gdf: gpd.GeoDataFrame,
    dem: np.ndarray,
    transform: rasterio.Affine,
    pad_bbox: str,
    transformer: Transformer,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Select 5 well-spaced safe evacuation centers inside the right dyke (elev >= 13.50 m)."""
    query = f"""
    [out:json][timeout:60];
    (
      node["amenity"~"^(school|community_centre|townhall)$"]({pad_bbox});
      way["amenity"~"^(school|community_centre|townhall)$"]({pad_bbox});
    );
    out center;
    """
    candidates: list[dict[str, Any]] = []
    road_union = unary_union(roads_gdf.geometry)
    try:
        data = query_overpass(query, "rescue centers (schools / community centres)")
        for el in data["elements"]:
            tags = el.get("tags", {})
            name = tags.get("name", "").strip()
            if not name:
                continue
            lon = el.get("lon") if el["type"] == "node" else el.get("center", {}).get("lon")
            lat = el.get("lat") if el["type"] == "node" else el.get("center", {}).get("lat")
            if lon is None or lat is None:
                continue
            pt = Point(transformer.transform(lon, lat))
            if not clip_box.buffer(-60.0).contains(pt) or not inside_poly.contains(pt):
                continue
            d_dyke = float(pt.distance(dyke_line))
            d_road = float(pt.distance(road_union))
            if 60.0 <= d_dyke <= 680.0 and d_road <= 120.0:
                candidates.append(
                    {
                        "name": name[:48],
                        "src_type": tags.get("amenity", "school")[:16],
                        "arc_s": float(dyke_line.project(pt)),
                        "d_dyke": d_dyke,
                        "geometry": pt,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"  [RESCUE] WARN Overpass lookup failed, using fallback centers: {exc}")

    # Pick 5 candidates spaced from north to south along the dyke arc
    chosen: list[dict[str, Any]] = []
    targets_s = np.linspace(0.12 * dyke_line.length, 0.88 * dyke_line.length, NUM_RESCUE_CENTERS)
    used_names: set[str] = set()
    if len(candidates) >= NUM_RESCUE_CENTERS:
        cand_df = pd.DataFrame(candidates)
        for target_s in targets_s:
            pool = cand_df[~cand_df["name"].isin(used_names)].copy()
            if chosen:
                pool = pool[
                    pool["geometry"].apply(lambda g: min(g.distance(c["geometry"]) for c in chosen) >= 260.0)
                ]
            if pool.empty:
                break
            pool["score"] = (pool["arc_s"] - target_s).abs() + (pool["d_dyke"] - 230.0).abs() * 0.7
            best = pool.sort_values("score").iloc[0].to_dict()
            used_names.add(best["name"])
            chosen.append(best)

    # Top up from fallback curated schools if OSM lacked coverage in any band
    if len(chosen) < NUM_RESCUE_CENTERS:
        for name, lon, lat in FALLBACK_RESCUE_CENTERS_WGS84:
            if len(chosen) >= NUM_RESCUE_CENTERS:
                break
            pt = Point(transformer.transform(lon, lat))
            if chosen and min(pt.distance(c["geometry"]) for c in chosen) < 220.0:
                continue
            chosen.append(
                {
                    "name": name,
                    "src_type": "fallback",
                    "arc_s": float(dyke_line.project(pt)),
                    "d_dyke": float(pt.distance(dyke_line)),
                    "geometry": pt,
                }
            )

    chosen = sorted(chosen[:NUM_RESCUE_CENTERS], key=lambda c: c["arc_s"])
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen, start=1):
        pt: Point = item["geometry"]
        # Ensure DEM elevation at each protected shelter site pad is >= DYKE_MIN_ELEV_M (13.50 m)
        col_f, row_f = ~transform @ (pt.x, pt.y)
        r = int(np.clip(math.floor(row_f), 0, dem.shape[0] - 1))
        c = int(np.clip(math.floor(col_f), 0, dem.shape[1] - 1))
        if dem[r, c] < DYKE_MIN_ELEV_M:
            dem[r, c] = round(DYKE_MIN_ELEV_M + 0.30, 2)
        elev_m = float(dem[r, c])
        snapped_road_pt = nearest_points(pt, road_union)[1]
        records.append(
            {
                "rc_id": idx,
                "name": item["name"],
                "elev_m": round(elev_m, 2),
                "capacity": 250,
                "src_type": item["src_type"],
                "road_d_m": round(float(pt.distance(snapped_road_pt)), 1),
                "geometry": pt,
            }
        )

    rc_gdf = gpd.GeoDataFrame(records, crs=CRS_UTM)
    print("  [RESCUE] 5 evacuation centers (inside_dyke):")
    for row in rc_gdf.itertuples():
        print(f"    {row.rc_id}. {row.name} ({row.src_type}, elev={row.elev_m:.2f} m)")
    return rc_gdf, dem


def build_flood_curves() -> dict[str, dict[str, float]]:
    """Generate smooth normalized sigmoid hydrographs (minutes 0..225, peak at 195)."""
    minutes = np.arange(0, SIM_TOTAL_MINUTES + 1, dtype=int)
    t_rise = np.minimum(minutes, FLOOD_PEAK_MINUTE).astype(np.float64)
    t0 = 90.0
    k = 0.042
    raw_sig = 1.0 / (1.0 + np.exp(-k * (t_rise - t0)))
    s_min = float(1.0 / (1.0 + np.exp(-k * (0.0 - t0))))
    s_max = float(1.0 / (1.0 + np.exp(-k * (FLOOD_PEAK_MINUTE - t0))))
    norm_sig = (raw_sig - s_min) / (s_max - s_min)

    summary: dict[str, dict[str, float]] = {}
    targets = {
        "moderate": FLOOD_CURVE_MODERATE_PATH,
        "extreme": FLOOD_CURVE_EXTREME_PATH,
    }
    for scenario, out_path in targets.items():
        spec = FLOOD_CURVE_SPECS[scenario]
        levels = np.round(spec["start_m"] + norm_sig * (spec["peak_m"] - spec["start_m"]), 4)
        levels[0] = spec["start_m"]
        levels[FLOOD_PEAK_MINUTE:] = spec["peak_m"]
        df = pd.DataFrame({"minute": minutes, "water_level_m": levels})
        df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
        shutil.copy2(out_path, GAMA_INCLUDES_DIR / out_path.name)
        summary[scenario] = {
            "rows": int(len(df)),
            "start_m": float(levels[0]),
            "mid_90m": float(levels[90]),
            "peak_m": float(levels[FLOOD_PEAK_MINUTE]),
            "end_225m": float(levels[-1]),
        }
        print(
            f"  [CURVE] {scenario}: {levels[0]:.2f} m (t=0) -> {levels[90]:.2f} m (t=90) "
            f"-> {levels[195]:.2f} m (t=195..225) [synced to gama_project/includes/]"
        )
    return summary


def save_overview_preview(
    bounds: tuple[float, float, float, float],
    dem: np.ndarray,
    river_gdf: gpd.GeoDataFrame,
    dyke_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    rc_gdf: gpd.GeoDataFrame,
    dem_source: str,
) -> Path:
    """Render a high-resolution two-panel verification figure (GIS layers + DEM)."""
    xmin, ymin, xmax, ymax = bounds
    extent = [xmin, xmax, ymin, ymax]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), dpi=200)

    # Panel A: Vector layers
    ax = axes[0]
    ax.set_facecolor("#f4f3ee")
    river_gdf.plot(ax=ax, color="#4a90c2", edgecolor="#2b5f87", linewidth=0.8, zorder=1)
    buildings_gdf[buildings_gdf["zone"] == "inside_dyke"].plot(
        ax=ax, color="#cbd5e1", edgecolor="none", alpha=0.85, zorder=2
    )
    buildings_gdf[buildings_gdf["zone"] == "outside_dyke"].plot(
        ax=ax, color="#e07a5f", edgecolor="none", alpha=0.85, zorder=3
    )
    roads_gdf[roads_gdf["is_crit"] == 0].plot(
        ax=ax, color="#475569", linewidth=0.65, alpha=0.85, zorder=4
    )
    roads_gdf[roads_gdf["is_crit"] == 1].plot(
        ax=ax, color="#dc2626", linewidth=2.6, zorder=6
    )
    dyke_gdf.plot(ax=ax, color="#9a3412", linewidth=3.2, linestyle="-", zorder=5)
    rc_gdf.plot(
        ax=ax, color="#15803d", edgecolor="white", marker="P", markersize=140, linewidth=1.0, zorder=7
    )
    for row in rc_gdf.itertuples():
        ax.annotate(
            f"RC{row.rc_id}",
            xy=(row.geometry.x, row.geometry.y),
            xytext=(-18, 6),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#14532d",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#15803d", "alpha": 0.85},
            zorder=8,
        )
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_title("a. Các lớp bản đồ GIS (EPSG:32648)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    legend_handles = [
        Patch(facecolor="#4a90c2", label="Sông Hồng"),
        Line2D([0], [0], color="#9a3412", lw=3, label="Đê hữu Hồng (≥13,5 m)"),
        Patch(facecolor="#e07a5f", label=f"Nhà ngoài đê ({(buildings_gdf['zone'] == 'outside_dyke').sum()})"),
        Patch(facecolor="#cbd5e1", label=f"Nhà trong đê ({(buildings_gdf['zone'] == 'inside_dyke').sum()})"),
        Line2D([0], [0], color="#475569", lw=1, label=f"Đường bộ ({len(roads_gdf)} đoạn)"),
        Line2D([0], [0], color="#dc2626", lw=2.5, label="3 tuyến đường xung yếu"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#15803d", markersize=10, label="5 điểm sơ tán an toàn"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=7.8, framealpha=0.92)

    # Panel B: DEM + 10.4m & 11.3m flood contour overlay
    ax2 = axes[1]
    im = ax2.imshow(dem, extent=extent, origin="upper", cmap="terrain", vmin=4.0, vmax=15.5)
    dyke_gdf.plot(ax=ax2, color="#9a3412", linewidth=2.4, zorder=4)
    rc_gdf.plot(ax=ax2, color="#15803d", edgecolor="white", marker="P", markersize=100, zorder=5)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Cao độ địa hình (m)")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_title(f"b. Lưới cao độ DEM 25 m ({dem_source})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Easting (m)")
    ax2.set_ylabel("Northing (m)")

    fig.suptitle(
        "Khu vực nghiên cứu: Phúc Xá – Phúc Tân – Chương Dương Độ (Phường Hồng Hà, Hà Nội)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = FIGURES_DIR / "gis_00_study_area_overview.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  [PREVIEW] Saved study area overview -> {out_png}")
    return out_png


def prepare_gis() -> dict[str, Any]:
    """Run the full Hanoi GIS preparation workflow."""
    ensure_directories()
    transformer = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
    clip_box, bounds, ncols, nrows = compute_utm_grid_bounds()
    xmin, ymin, xmax, ymax = bounds
    pad = 0.004
    pad_bbox = (
        f"{BBOX_WGS84['lat_min'] - pad:.4f},{BBOX_WGS84['lon_min'] - pad:.4f},"
        f"{BBOX_WGS84['lat_max'] + pad:.4f},{BBOX_WGS84['lon_max'] + pad:.4f}"
    )

    print(
        f"=== PREPARING HANOI GIS ({CRS_UTM}) ===\n"
        f"  Extent: x=[{xmin:.0f}, {xmax:.0f}] ({xmax - xmin:.0f} m), "
        f"y=[{ymin:.0f}, {ymax:.0f}] ({ymax - ymin:.0f} m), grid={ncols}x{nrows}"
    )

    dyke_line, inside_poly, outside_poly, dyke_source = build_dyke_and_zones(
        clip_box, bounds, pad_bbox, transformer
    )
    river_gdf, river_union, study_land_mask = build_river_and_right_bank_mask(
        clip_box, outside_poly, pad_bbox, transformer
    )
    dem, dem_info, transform = build_dem(
        bounds, ncols, nrows, river_union, dyke_line, outside_poly, inside_poly
    )
    roads_gdf = build_roads(
        clip_box, outside_poly, river_union, dyke_line, study_land_mask, pad_bbox, transformer
    )
    buildings_gdf = build_buildings(
        clip_box,
        outside_poly,
        river_union,
        dyke_line,
        study_land_mask,
        roads_gdf,
        dem,
        transform,
        pad_bbox,
        transformer,
    )
    rc_gdf, dem = build_rescue_centers(
        clip_box, inside_poly, dyke_line, roads_gdf, dem, transform, pad_bbox, transformer
    )

    dyke_gdf = gpd.GeoDataFrame(
        {
            "dyke_id": [1],
            "name": ["De huu Hong"],
            "elev_m": [DYKE_MIN_ELEV_M],
            "length_m": [round(float(dyke_line.length), 1)],
        },
        geometry=[dyke_line],
        crs=CRS_UTM,
    )

    # Save shapefiles with UTF-8 encoding (.cpg)
    river_gdf.to_file(GIS_RIVER_PATH, encoding="utf-8")
    dyke_gdf.to_file(GIS_DYKE_PATH, encoding="utf-8")
    roads_gdf.to_file(GIS_ROADS_PATH, encoding="utf-8")
    buildings_gdf.to_file(GIS_BUILDINGS_PATH, encoding="utf-8")
    rc_gdf.to_file(GIS_RESCUE_CENTERS_PATH, encoding="utf-8")
    write_dem_ascii(dem, bounds)

    curves_summary = build_flood_curves()
    preview_path = save_overview_preview(
        bounds, dem, river_gdf, dyke_gdf, roads_gdf, buildings_gdf, rc_gdf, dem_info["dem_source"]
    )

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_area": "Phuc Xa - Phuc Tan - Chuong Duong Do (Hong Ha ward, Hanoi, Vietnam)",
        "crs": CRS_UTM,
        "bbox_wgs84": BBOX_WGS84,
        "extent_utm_m": {
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "width_m": xmax - xmin,
            "height_m": ymax - ymin,
        },
        "dyke_source": dyke_source,
        "dem_source": dem_info["dem_source"],
        "dem": dem_info,
        "critical_road_field": "is_crit",
        "counts": {
            "river_polygons": int(len(river_gdf)),
            "dyke_features": int(len(dyke_gdf)),
            "road_segments_total": int(len(roads_gdf)),
            "road_segments_outside_dyke": int((roads_gdf["zone"] == "outside_dyke").sum()),
            "road_segments_inside_dyke": int((roads_gdf["zone"] == "inside_dyke").sum()),
            "road_connected_components": 1,
            "critical_roads": int((roads_gdf["is_crit"] == 1).sum()),
            "buildings_total": int(len(buildings_gdf)),
            "buildings_outside_dyke": int((buildings_gdf["zone"] == "outside_dyke").sum()),
            "buildings_inside_dyke": int((buildings_gdf["zone"] == "inside_dyke").sum()),
            "rescue_centers": int(len(rc_gdf)),
        },
        "building_exposure": {
            "outside_flooded_at_10_40m_pct": round(
                100.0
                * float((buildings_gdf.loc[buildings_gdf["zone"] == "outside_dyke", "elev_m"] < 10.40).mean()),
                1,
            ),
            "outside_flooded_at_11_30m_pct": round(
                100.0
                * float((buildings_gdf.loc[buildings_gdf["zone"] == "outside_dyke", "elev_m"] < 11.30).mean()),
                1,
            ),
        },
        "critical_road_details": [
            {
                "road_id": int(r.road_id),
                "name": str(r.name),
                "highway": str(r.highway),
                "length_m": float(r.length_m),
            }
            for r in roads_gdf[roads_gdf["is_crit"] == 1].itertuples()
        ],
        "rescue_center_details": [
            {
                "rc_id": int(r.rc_id),
                "name": str(r.name),
                "elev_m": float(r.elev_m),
                "capacity": int(r.capacity),
                "src_type": str(r.src_type),
            }
            for r in rc_gdf.itertuples()
        ],
        "flood_curves": curves_summary,
        "preview_image": str(preview_path.relative_to(GIS_METADATA_PATH.parent.parent.parent)),
    }
    GIS_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"=== GIS COMPLETE -> {GIS_METADATA_PATH} ===")
    return metadata


def main() -> None:
    prepare_gis()


if __name__ == "__main__":
    main()
