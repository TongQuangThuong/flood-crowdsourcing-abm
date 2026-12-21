"""Generate synchronized Hue households, physical incidents, and crowd event streams (Phase 2).

Implements Plan V2.1, Sections 5.2.2, 5.2.3, 6, and Phase-1 transition notes (Section 8):
  1. Exact physics reuse from Phase 1 (src/prepare_gis_hue.py):
       - Same 25 m FABDEM V1-2 dem.asc & river.shp (is_source == 1, <= 0.50 m)
       - connected_flood_levels(dem, sources) for 8-connected hydraulic inundation
       - road_wet_levels() & road_is_cut() for road/bridge cuts (rising & receding)
       - Exact full-precision (x, y, elev_m) from buildings_footprints_hue.csv (never cm-rounded)
       - Exact road-graph connectivity from each household's nearest road to the 6 rescue
         centers' access_road_id (gis_metadata.json)
  2. Synchronized household population (households.csv):
       - 1,000 representative households, exact NSO 2024 Hue size counts -> 3,656 people
       - Area-weighted allocation across residential-capable footprints in 4 subzones
       - Shared-footprint asset split (asset_area_m2 = home_area_m2 / hh_in_footprint)
       - Upper-floor refuge from OSM levels when present, else fixed per-subzone probability
       - 15 vulnerable households (selected unconditioned on flood; never self-report SOS)
       - Dedicated RNG stream strictly isolated from flood/offset/delay/crowd RNG
  3. Physical incidents (incidents.csv):
       - help_shelter, deliver_supply, close_road, inform_alert computed with single water
         level offset H(t) = water_level_m[t] + offset_m, checking t=0 (pre_existing) and
         receding water (end_minute).
  4. Offline candidate event streams (NO offline deduplication — causal online dedup in GAMA):
       - Stratified 360 candidate reports per (flood, seed) from locked test_predictions_best.csv
       - Hotspot multi-report duplicates, unreported incidents, neighbor reports for vulnerable HH
       - Changing datum offset preserves target & delay if incident still occurs, drops if absent
       - Changing delay profile preserves households, incidents, targets, and predictions identically
       - Never clamps reports arriving after minute 900 back to 900
       - crowd_events_ml.csv (TH2): filters pred_label == irrelevant, locked triage priority, NO true labels
       - crowd_events_oracle.csv (Oracle): filters true_label == irrelevant, reference labels & priorities
        - report_links.csv: private environment keys for causal checks at observation time
       - results/event_audit/<scenario>.csv: full audit log for post-run evaluation
       - Byte-for-byte sync from data/gama_inputs/<scenario>/ to gama_project/includes/<scenario>/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh
from rasterio.features import rasterize
from rasterio.transform import from_origin, rowcol
from shapely.geometry import Point

from src.config import (
    BUILDINGS_FOOTPRINTS_PATH,
    CANDIDATE_REPORTS_PER_SCENARIO,
    CRITICAL_ROAD_REPORT_WEIGHT,
    CROWD_DEDUP_RADIUS_M,
    CROWD_DEDUP_WINDOW_MIN,
    CROWD_DELAY_PROFILES_MIN,
    INITIAL_URGENT_OBSERVATION_WINDOW_MIN,
    CROWD_EVENT_COLUMNS,
    DUPLICATE_REPORT_GAP_MIN_RANGE,
    EVENT_AUDIT_COLUMNS,
    EVENT_AUDIT_DIR,
    FLOOD_CURVE_PATHS,
    FLOOD_SCENARIOS,
    GAMA_INCLUDES_DIR,
    GAMA_INPUTS_DIR,
    GIS_DEM_PATH,
    GIS_METADATA_PATH,
    GIS_RIVER_PATH,
    GIS_ROADS_PATH,
    HOTSPOT_DUPLICATE_SHARE,
    HOUSEHOLD_COLUMNS,
    HOUSEHOLD_SIZE_COUNTS_1000,
    INCIDENT_COLUMNS,
    INCIDENT_DELIVER_SUPPLY_DEPTH_M,
    INCIDENT_HELP_SHELTER_NO_REFUGE_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M,
    INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_UPPER_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_UPPER_OPEN_DEPTH_M,
    LABEL_NAMES,
    NB_HOUSEHOLDS,
    NB_SIMULATED_PEOPLE,
    NB_VULNERABLE_HOUSEHOLDS,
    NON_REACTING_RATE,
    NON_RESIDENTIAL_AMENITIES,
    REPORT_LINK_COLUMNS,
    RIVER_CARVE_MAX_ELEV_M,
    SENSITIVITY_SEEDS,
    SERVICE_LABELS,
    SIM_SEEDS,
    SIM_TOTAL_MINUTES,
    SUBZONES,
    TEST_PREDICTIONS_BEST_PATH,
    TRAIN_PATH,
    UPPER_REFUGE_FLOOR_HEIGHT_M,
    UPPER_REFUGE_PROB_BY_SUBZONE,
    VULNERABLE_NEIGHBOR_REPORT_RADIUS_M,
    WATER_LEVEL_OFFSETS_M,
    ensure_directories,
    scenario_name,
)
from src.model_validation import verify_predictions
from src.prepare_gis_hue import connected_flood_levels, road_is_cut, road_wet_levels


# ------------------------------------------------------------------------------
# GIS & hydraulic context (loaded once and reused across all scenarios)
# ------------------------------------------------------------------------------


def _pt_key(pt: tuple[float, float]) -> tuple[float, float]:
    return (round(float(pt[0]), 2), round(float(pt[1]), 2))


def _read_esri_ascii(path: Path) -> tuple[dict[str, float], np.ndarray]:
    lines = path.read_text(encoding="ascii").strip().splitlines()
    header: dict[str, float] = {}
    for line in lines[:6]:
        key, val = line.split()
        header[key.lower()] = float(val)
    grid = np.loadtxt(lines[6:], dtype=np.float64)
    if grid.shape != (int(header["nrows"]), int(header["ncols"])):
        raise ValueError(f"DEM shape mismatch in {path}")
    return header, grid


def largest_remainder_apportion(weights: dict[str, float], total: int) -> dict[str, int]:
    """Deterministic largest-remainder apportionment preserving exact sum == total."""
    total_w = float(sum(weights.values()))
    if total_w <= 0.0:
        raise ValueError("Total weight must be positive")
    exact = {k: total * float(w) / total_w for k, w in weights.items()}
    floors = {k: int(math.floor(v)) for k, v in exact.items()}
    rem = total - sum(floors.values())
    order = sorted(weights.keys(), key=lambda k: (-(exact[k] - floors[k]), k))
    for k in order[:rem]:
        floors[k] += 1
    assert sum(floors.values()) == total
    return floors


def compute_road_shelter_disconnect_stages(
    roads_gdf: gpd.GeoDataFrame,
    shelter_access_road_ids: set[int],
) -> dict[int, float]:
    """Exact lowest water stage H at which each road loses all open paths to all shelters.

    Because road_is_cut(H, pass_lvl, wet_lvl, is_bridge) is monotone in H with exact
    threshold cut_stage = pass_lvl (bridges) or max(pass_lvl, wet_lvl) (surface roads),
    sweeping edges in descending cut_stage with Union-Find yields the exact stage H_disc
    such that road r can reach >= 1 open rescue center access road iff (H <= 0 or H < H_disc).
    Works identically for rising and receding water.
    """
    parent: dict[tuple[float, float], tuple[float, float]] = {}
    has_shelter: dict[tuple[float, float], bool] = {}

    def find(x: tuple[float, float]) -> tuple[float, float]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        parent[rb] = ra
        has_shelter[ra] = has_shelter[ra] or has_shelter[rb]
        return ra

    edges_by_stage: dict[float, list[tuple[int, tuple[float, float], tuple[float, float]]]] = defaultdict(list)
    all_edges: list[tuple[int, tuple[float, float], tuple[float, float], float]] = []

    for r in roads_gdf.itertuples():
        coords = list(r.geometry.coords)
        u, v = _pt_key(coords[0]), _pt_key(coords[-1])
        if u not in parent:
            parent[u] = u
            has_shelter[u] = False
        if v not in parent:
            parent[v] = v
            has_shelter[v] = False
        cut_stage = float(r.pass_lvl) if int(r.is_bridge) == 1 else max(float(r.pass_lvl), float(r.wet_lvl))
        rid = int(r.road_id)
        edges_by_stage[cut_stage].append((rid, u, v))
        all_edges.append((rid, u, v, cut_stage))

    disconnect_stage: dict[int, float] = {}
    open_unconnected: list[tuple[int, tuple[float, float]]] = []

    for stage in sorted(edges_by_stage.keys(), reverse=True):
        for rid, u, v in edges_by_stage[stage]:
            root = union(u, v)
            if rid in shelter_access_road_ids:
                has_shelter[root] = True
            open_unconnected.append((rid, u))

        still_unconnected: list[tuple[int, tuple[float, float]]] = []
        for rid, u in open_unconnected:
            if has_shelter[find(u)]:
                disconnect_stage[rid] = float(stage)
            else:
                still_unconnected.append((rid, u))
        open_unconnected = still_unconnected

    for rid, _ in open_unconnected:
        disconnect_stage[rid] = 0.0

    assert len(disconnect_stage) == len(roads_gdf)
    return disconnect_stage


@dataclass
class HueGISContext:
    dem: np.ndarray
    transform: Any
    river_sources: np.ndarray
    flood_levels: np.ndarray
    roads_gdf: gpd.GeoDataFrame
    road_midpoints: dict[int, tuple[float, float]]
    road_disconnect_stage: dict[int, float]
    shelter_access_road_ids: set[int]
    res_footprints_df: pd.DataFrame
    flood_curves: dict[str, np.ndarray]
    best_preds_df: pd.DataFrame
    medical_supply_share: float


def load_hue_gis_context() -> HueGISContext:
    """Load Phase 1 Hue GIS layers, verify physics parity, and load locked ML test predictions."""
    header, dem = _read_esri_ascii(GIS_DEM_PATH)
    size = header["cellsize"]
    transform = from_origin(header["xllcorner"], header["yllcorner"] + len(dem) * size, size, size)

    river = gpd.read_file(GIS_RIVER_PATH)
    touched = rasterize(
        river[river["is_source"] == 1].geometry,
        out_shape=dem.shape,
        transform=transform,
        all_touched=True,
    )
    river_sources = (touched == 1) & (dem <= RIVER_CARVE_MAX_ELEV_M + 0.001)
    flood_levels = connected_flood_levels(dem, river_sources)

    roads = gpd.read_file(GIS_ROADS_PATH)
    recomputed_wet = road_wet_levels(roads.geometry, flood_levels, transform)
    if not np.allclose(recomputed_wet, roads["wet_lvl"].to_numpy(dtype=np.float64), atol=1e-5):
        raise RuntimeError("Recomputed road_wet_levels does not match roads.shp wet_lvl!")

    road_midpoints: dict[int, tuple[float, float]] = {}
    for r in roads.itertuples():
        mid = r.geometry.interpolate(0.5, normalized=True)
        road_midpoints[int(r.road_id)] = (round(float(mid.x), 3), round(float(mid.y), 3))

    meta = json.loads(GIS_METADATA_PATH.read_text(encoding="utf-8"))
    shelter_access_road_ids = {int(d["access_road_id"]) for d in meta["rescue_centers"]["details"]}
    road_disconnect_stage = compute_road_shelter_disconnect_stages(roads, shelter_access_road_ids)

    # Load buildings_footprints_hue.csv with FULL coordinate precision (never round x,y to cm)
    fp = pd.read_csv(BUILDINGS_FOOTPRINTS_PATH, encoding="utf-8")
    am_norm = fp["osm_amenity"].fillna("").astype(str).str.strip().str.lower()
    non_res_set = set(NON_RESIDENTIAL_AMENITIES)
    res_fp = fp[~am_norm.isin(non_res_set) & (am_norm == "")].copy().reset_index(drop=True)
    res_fp = res_fp.sort_values("footprint_id", kind="mergesort").reset_index(drop=True)

    # Exact DEM row, col and connected flood threshold for every residential footprint
    rows, cols = rowcol(transform, res_fp["x"].to_numpy(dtype=np.float64), res_fp["y"].to_numpy(dtype=np.float64))
    res_fp["dem_row"] = np.asarray(rows, dtype=int)
    res_fp["dem_col"] = np.asarray(cols, dtype=int)
    res_fp["home_wet_lvl"] = np.round(flood_levels[res_fp["dem_row"], res_fp["dem_col"]], 3)

    # Snap each residential footprint to its nearest road segment in roads.shp
    road_geoms = roads.geometry.to_numpy()
    road_ids_arr = roads["road_id"].to_numpy(dtype=int)
    road_tree = sh.STRtree(road_geoms)
    pts = sh.points(res_fp["x"].to_numpy(dtype=np.float64), res_fp["y"].to_numpy(dtype=np.float64))
    nearest_road_pos = road_tree.nearest(pts)
    res_fp["home_road_id"] = road_ids_arr[nearest_road_pos]

    # Load 901-row flood curves
    flood_curves: dict[str, np.ndarray] = {}
    for flood in FLOOD_SCENARIOS:
        fc = pd.read_csv(FLOOD_CURVE_PATHS[flood], encoding="utf-8")
        if len(fc) != SIM_TOTAL_MINUTES + 1:
            raise ValueError(f"Expected 901 rows in {FLOOD_CURVE_PATHS[flood]}")
        flood_curves[flood] = fc["water_level_m"].to_numpy(dtype=np.float64)

    if not TEST_PREDICTIONS_BEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing locked best model predictions: {TEST_PREDICTIONS_BEST_PATH}. "
            "Run src.evaluate_models first."
        )
    verify_predictions()
    best_preds_df = pd.read_csv(TEST_PREDICTIONS_BEST_PATH, encoding="utf-8")
    train = pd.read_csv(TRAIN_PATH, usecols=["label", "priority"])
    supply = train.loc[train["label"] == "deliver_supply", "priority"]
    if supply.empty or not supply.isin([2, 3]).all():
        raise ValueError("Expected supply priorities 2 or 3 in train.csv")

    return HueGISContext(
        dem=dem,
        transform=transform,
        river_sources=river_sources,
        flood_levels=flood_levels,
        roads_gdf=roads,
        road_midpoints=road_midpoints,
        road_disconnect_stage=road_disconnect_stage,
        shelter_access_road_ids=shelter_access_road_ids,
        res_footprints_df=res_fp,
        flood_curves=flood_curves,
        best_preds_df=best_preds_df,
        medical_supply_share=float(supply.eq(3).mean()),
    )


# ------------------------------------------------------------------------------
# 1. Synchronized household population (depends ONLY on sim_seed)
# ------------------------------------------------------------------------------


def generate_households(sim_seed: int, ctx: HueGISContext) -> pd.DataFrame:
    """Generate 1,000 representative Hue households (3,656 people, 15 vulnerable) from sim_seed."""
    rng = np.random.default_rng(np.random.SeedSequence([int(sim_seed), 1001]))
    res_fp = ctx.res_footprints_df

    # Exact subzone quotas proportional to residential footprint area
    area_by_sz = {
        sz: float(res_fp.loc[res_fp["subzone"] == sz, "area_m2"].sum())
        for sz in SUBZONES
    }
    sz_quotas = largest_remainder_apportion(area_by_sz, NB_HOUSEHOLDS)

    # Exact NSO 2024 Hue household size vector shuffled deterministically
    sizes_list: list[int] = []
    for sz_val, cnt in sorted(HOUSEHOLD_SIZE_COUNTS_1000.items()):
        sizes_list.extend([int(sz_val)] * int(cnt))
    assert len(sizes_list) == NB_HOUSEHOLDS
    assert sum(sizes_list) == NB_SIMULATED_PEOPLE
    sizes_arr = np.array(sizes_list, dtype=int)
    rng.shuffle(sizes_arr)

    # Sample footprints within each subzone proportional to area_m2 (with replacement for large compounds)
    chosen_indices: list[int] = []
    for sz in SUBZONES:
        sub = res_fp[res_fp["subzone"] == sz]
        weights = sub["area_m2"].to_numpy(dtype=np.float64)
        probs = weights / weights.sum()
        picks = rng.choice(sub.index.to_numpy(), size=sz_quotas[sz], replace=True, p=probs)
        chosen_indices.extend(int(i) for i in picks)

    chosen_fp = res_fp.loc[chosen_indices].reset_index(drop=True)

    # Compute hh_in_footprint so shared buildings split asset_area_m2 cleanly without double-counting
    fp_counts = chosen_fp["footprint_id"].value_counts().to_dict()

    # Assign has_upper_refuge ONCE per unique footprint_id (deterministic order)
    unique_fps = (
        chosen_fp[["footprint_id", "subzone", "elev_m", "levels"]]
        .drop_duplicates(subset=["footprint_id"])
        .sort_values("footprint_id", kind="mergesort")
    )
    fp_refuge: dict[int, tuple[int, float]] = {}
    for row in unique_fps.itertuples():
        fid = int(row.footprint_id)
        if pd.notna(row.levels) and str(row.levels).strip() != "":
            has_ref = int(float(row.levels) >= 2.0)
        else:
            p_ref = UPPER_REFUGE_PROB_BY_SUBZONE[str(row.subzone)]
            has_ref = int(rng.random() < p_ref)
        ref_elev = (
            round(float(row.elev_m) + UPPER_REFUGE_FLOOR_HEIGHT_M, 3)
            if has_ref == 1
            else round(float(row.elev_m), 3)
        )
        fp_refuge[fid] = (has_ref, ref_elev)

    # Select exactly 15 vulnerable households unconditioned on flood elevation
    vuln_flags = np.zeros(NB_HOUSEHOLDS, dtype=int)
    vuln_idx = rng.choice(NB_HOUSEHOLDS, size=NB_VULNERABLE_HOUSEHOLDS, replace=False)
    vuln_flags[vuln_idx] = 1

    # Baseline household behavioral draws (shared identically across TH1, TH2, Oracle)
    non_reacting = (rng.random(NB_HOUSEHOLDS) < NON_REACTING_RATE).astype(int)
    reaction_delay_min = rng.integers(3, 19, size=NB_HOUSEHOLDS, dtype=int)
    evac_depth_trigger_m = np.round(rng.uniform(0.25, 0.55, size=NB_HOUSEHOLDS), 3)

    rows: list[dict[str, Any]] = []
    for i, r in enumerate(chosen_fp.itertuples()):
        fid = int(r.footprint_id)
        n_same = int(fp_counts[fid])
        has_ref, ref_elev = fp_refuge[fid]
        rows.append(
            {
                "household_id": f"HH_{i + 1:04d}",
                "household_size": int(sizes_arr[i]),
                "footprint_id": fid,
                "bld_id": int(r.bld_id),
                "subzone": str(r.subzone),
                "home_x": float(r.x),  # Full 6-decimal precision preserved!
                "home_y": float(r.y),
                "home_area_m2": round(float(r.area_m2), 2),
                "asset_area_m2": round(float(r.area_m2) / n_same, 4),
                "hh_in_footprint": n_same,
                "home_elev_m": round(float(r.elev_m), 3),
                "home_wet_lvl": round(float(r.home_wet_lvl), 3),
                "dem_row": int(r.dem_row),
                "dem_col": int(r.dem_col),
                "home_road_id": int(r.home_road_id),
                "has_upper_refuge": has_ref,
                "refuge_floor_elev_m": ref_elev,
                "vulnerable": int(vuln_flags[i]),
                "non_reacting": int(non_reacting[i]),
                "reaction_delay_min": int(reaction_delay_min[i]),
                "evac_depth_trigger_m": float(evac_depth_trigger_m[i]),
            }
        )

    hh_df = pd.DataFrame(rows)[HOUSEHOLD_COLUMNS]
    assert len(hh_df) == NB_HOUSEHOLDS
    assert int(hh_df["household_size"].sum()) == NB_SIMULATED_PEOPLE
    assert int(hh_df["vulnerable"].sum()) == NB_VULNERABLE_HOUSEHOLDS
    return hh_df


# ------------------------------------------------------------------------------
# 2. Physical incidents (same DEM, 8-conn flood fill, road_is_cut & shelter graph)
# ------------------------------------------------------------------------------


def generate_incidents(
    flood: str,
    offset_m: float,
    households_df: pd.DataFrame,
    ctx: HueGISContext,
    *,
    sim_seed: int,
) -> pd.DataFrame:
    """Compute physical incidents for (flood, offset_m) over minutes 0..900."""
    # Add water level offset ONCE
    stages = ctx.flood_curves[flood] + float(offset_m)  # shape (901,)
    n_t = len(stages)
    assert n_t == SIM_TOTAL_MINUTES + 1

    # Household vectorized timelines: (1000, 901)
    hh_wet_lvl = households_df["home_wet_lvl"].to_numpy(dtype=np.float64)[:, None]
    hh_elev = households_df["home_elev_m"].to_numpy(dtype=np.float64)[:, None]
    hh_ref_elev = households_df["refuge_floor_elev_m"].to_numpy(dtype=np.float64)[:, None]
    hh_has_ref = households_df["has_upper_refuge"].to_numpy(dtype=int)[:, None] == 1
    hh_vuln = households_df["vulnerable"].to_numpy(dtype=int)[:, None] == 1
    hh_disc = np.array(
        [ctx.road_disconnect_stage[int(rid)] for rid in households_df["home_road_id"]],
        dtype=np.float64,
    )[:, None]

    H = stages[None, :]  # (1, 901)
    cell_wet = (H > 0.0) & (H >= hh_wet_lvl)
    depth = np.where(cell_wet, np.maximum(0.0, H - hh_elev), 0.0)
    road_disconn = (H > 0.0) & (H >= hh_disc)
    upper_safe = hh_has_ref & (H < hh_ref_elev)

    # Physical hazard masks per service type (Phase 3 monotonic 2x2 table)
    # Rows: upper_safe (False vs True) x road_disconn (False vs True) x vulnerable (False vs True)
    help_shelter_mask = cell_wet & np.where(
        ~upper_safe,
        np.where(
            ~road_disconn,
            depth >= np.where(
                hh_vuln,
                INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M,
                INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M,
            ),
            depth >= np.where(
                hh_vuln,
                INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_CUT_DEPTH_M,
                INCIDENT_HELP_SHELTER_NO_REFUGE_CUT_DEPTH_M,
            ),
        ),
        np.where(
            ~road_disconn,
            hh_vuln & (depth >= INCIDENT_HELP_SHELTER_VULN_UPPER_OPEN_DEPTH_M),
            depth >= np.where(
                hh_vuln,
                INCIDENT_HELP_SHELTER_VULN_UPPER_CUT_DEPTH_M,
                INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M,
            ),
        ),
    )
    deliver_supply_mask = (depth >= INCIDENT_DELIVER_SUPPLY_DEPTH_M) | road_disconn
    inform_alert_mask = cell_wet & (depth > 0.0)

    records: list[dict[str, Any]] = []

    hh_ids = households_df["household_id"].tolist()
    hh_subzones = households_df["subzone"].tolist()
    hh_xs = households_df["home_x"].to_numpy(dtype=np.float64)
    hh_ys = households_df["home_y"].to_numpy(dtype=np.float64)
    hh_vuln_1d = households_df["vulnerable"].to_numpy(dtype=int)
    # Synthetic medical need, assigned before sampling messages, also for unreported cases.
    # Draw for ALL households, so changing the datum cannot shift a surviving case's tier.
    medical_rng = np.random.default_rng([int(sim_seed), _stable_flood_hash(flood), 202603])
    medical_hh = {
        hid for hid in sorted(hh_ids) if medical_rng.random() < ctx.medical_supply_share
    }

    for svc_name, mask, base_prio in (
        ("help_shelter", help_shelter_mask, 3),
        ("deliver_supply", deliver_supply_mask, 2),
        ("inform_alert", inform_alert_mask, 1),
    ):
        active_any = mask.any(axis=1)
        for i in np.where(active_any)[0]:
            row_mask = mask[i]
            onset = int(np.argmax(row_mask))
            end_m = int((n_t - 1) - np.argmax(row_mask[::-1]))
            peak_d = round(float(depth[i].max()), 3)
            prio = base_prio
            if svc_name == "deliver_supply" and hh_ids[i] in medical_hh:
                prio = 3
            records.append(
                {
                    "target_id": hh_ids[i],
                    "target_type": "household",
                    "subzone": hh_subzones[i],
                    "target_x": float(hh_xs[i]),
                    "target_y": float(hh_ys[i]),
                    "onset_minute": onset,
                    "end_minute": end_m,
                    "pre_existing": int(onset == 0),
                    "service_type": svc_name,
                    "true_priority": int(prio),
                    "peak_depth_m": peak_d,
                    "vulnerable_target": int(hh_vuln_1d[i]),
                    "is_critical_road": 0,
                }
            )

    # Road cut incidents using exact road_is_cut() function from Phase 1
    for r in ctx.roads_gdf.itertuples():
        rid = int(r.road_id)
        pass_l = float(r.pass_lvl)
        wet_l = float(r.wet_lvl)
        is_br = int(r.is_bridge)
        cut_flags = [road_is_cut(float(h), pass_l, wet_l, is_br) for h in stages]
        if any(cut_flags):
            onset = cut_flags.index(True)
            end_m = (n_t - 1) - cut_flags[::-1].index(True)
            mx, my = ctx.road_midpoints[rid]
            records.append(
                {
                    "target_id": f"RD_{rid:04d}",
                    "target_type": "road",
                    "subzone": str(r.subzone),
                    "target_x": mx,
                    "target_y": my,
                    "onset_minute": int(onset),
                    "end_minute": int(end_m),
                    "pre_existing": int(onset == 0),
                    "service_type": "close_road",
                    "true_priority": 2,
                    "peak_depth_m": round(max(0.0, float(stages.max()) - pass_l), 3),
                    "vulnerable_target": 0,
                    "is_critical_road": int(r.is_crit),
                }
            )

    inc_df = pd.DataFrame(records)
    inc_df = inc_df.sort_values(
        by=["onset_minute", "service_type", "target_id"], kind="mergesort"
    ).reset_index(drop=True)
    inc_df.insert(0, "incident_id", [f"INC_{k + 1:05d}" for k in range(len(inc_df))])
    return inc_df[INCIDENT_COLUMNS]


# ------------------------------------------------------------------------------
# 3. Canonical candidate report plan (depends ONLY on flood & sim_seed)
# ------------------------------------------------------------------------------


def _stable_flood_hash(flood: str) -> int:
    return int(hashlib.sha256(flood.encode("utf-8")).hexdigest()[:8], 16)


def _find_vulnerable_with_neighbors(households_df: pd.DataFrame) -> set[str]:
    """Identify vulnerable households that have at least one non-vulnerable neighbor within 100 m."""
    non_vuln = households_df[households_df["vulnerable"] == 0]
    vuln = households_df[households_df["vulnerable"] == 1]
    if non_vuln.empty or vuln.empty:
        return set()
    nv_pts = sh.points(non_vuln["home_x"].to_numpy(), non_vuln["home_y"].to_numpy())
    tree = sh.STRtree(nv_pts)
    v_pts = sh.points(vuln["home_x"].to_numpy(), vuln["home_y"].to_numpy())
    hits = tree.query(v_pts, predicate="dwithin", distance=VULNERABLE_NEIGHBOR_REPORT_RADIUS_M)
    has_nb_indices = set(int(idx) for idx in hits[0])
    v_ids = vuln["household_id"].tolist()
    return {v_ids[idx] for idx in has_nb_indices}


def _report_window(
    inc: Any, stages: np.ndarray, refuge_floor: float | None,
) -> tuple[int, int] | None:
    """Intersect an ordinary household's SOS opportunity with loss of refuge.

    A potential incident may start while the household can still shelter upstairs.
    The two design floods have one crest. Take only the first continuous window
    even if a later curve has several crests. GAMA still checks the live need.
    """
    start, end = int(inc.onset_minute), int(inc.end_minute)
    if refuge_floor is None:
        return start, end
    lost = stages[start:end + 1] >= refuge_floor
    if not lost.any():
        return None
    first = int(lost.argmax())
    restored = np.flatnonzero(~lost[first:])
    if restored.size:
        end = start + first + int(restored[0]) - 1
    return start + first, end


def _assign_sos_households(
    targets: np.ndarray, weights: np.ndarray, has_window: np.ndarray, eligible: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace invalid SOS locations from the same tier, including neighbour reports."""
    missing = ~has_window[targets]
    if not missing.any():
        return targets
    available = np.zeros_like(has_window)
    available[eligible] = has_window[eligible]
    available[targets] = False
    pool = np.flatnonzero(available)
    count = int(missing.sum())
    if len(pool) < count:
        raise ValueError("Not enough distinct households for the primary SOS opportunities")
    chosen = targets.copy()
    chosen[missing] = rng.choice(pool, size=count, replace=False, p=weights[pool] / weights[pool].sum())
    return chosen


def build_candidate_report_plan(
    flood: str,
    sim_seed: int,
    households_df: pd.DataFrame,
    base_incidents_df: pd.DataFrame,
    ctx: HueGISContext,
) -> list[dict[str, Any]]:
    """Build deterministic 360-report candidate plan independent of datum offset and delay profile."""
    rng_crowd = np.random.default_rng(
        np.random.SeedSequence([int(sim_seed), _stable_flood_hash(flood), 202602])
    )
    preds = ctx.best_preds_df

    # Stratified sample of 360 candidate reports matching Figure Eight class proportions
    class_counts_source = {
        lbl: int((preds["true_label"] == lbl).sum()) for lbl in LABEL_NAMES
    }
    quotas = largest_remainder_apportion(class_counts_source, CANDIDATE_REPORTS_PER_SCENARIO)

    sampled_by_class: dict[str, pd.DataFrame] = {}
    for lbl in LABEL_NAMES:
        sub = preds[preds["true_label"] == lbl].sort_values("id", kind="mergesort")
        pick_idx = rng_crowd.choice(len(sub), size=quotas[lbl], replace=False)
        sampled_by_class[lbl] = sub.iloc[pick_idx].reset_index(drop=True)

    vuln_with_nb = _find_vulnerable_with_neighbors(households_df)
    # Separate re-draws and noise geography from the primary sampling stream.
    sos_rng = np.random.default_rng([int(sim_seed), _stable_flood_hash(flood), 202605])
    noise_rng = np.random.default_rng([int(sim_seed), _stable_flood_hash(flood), 202606])
    ordinary_upper = households_df.loc[
        (households_df["vulnerable"] == 0) & (households_df["has_upper_refuge"] == 1)
    ].set_index("household_id")["refuge_floor_elev_m"].to_dict()
    plan: list[dict[str, Any]] = []
    # IDs can break ties in GAMA. Keep them independent of label, prediction and arrival.
    id_rng = np.random.default_rng([int(sim_seed), _stable_flood_hash(flood), 202604])
    report_ids = iter(id_rng.permutation(CANDIDATE_REPORTS_PER_SCENARIO) + 1)

    # --- Actionable classes: bind to real baseline incidents with hotspot weights & duplicates ---
    subzone_boost = {
        "con_hen": 2.2,
        "dong_ba_gia_hoi": 1.6,
        "phu_hoi_vy_da": 1.4,
        "citadel_high": 0.8,
    }

    for svc in SERVICE_LABELS:
        cand_df = sampled_by_class[svc]
        m_total = len(cand_df)
        svc_inc = base_incidents_df[base_incidents_df["service_type"] == svc].reset_index(drop=True)
        if not m_total:
            continue

        # Offline spatial sampling only. Agents never receive the future peak depth.
        weights = np.zeros(len(svc_inc), dtype=np.float64)
        has_window = np.ones(len(svc_inc), dtype=bool)
        report_sources: list[str] = []
        for idx, inc in enumerate(svc_inc.itertuples()):
            if svc == "close_road":
                w = (
                    CRITICAL_ROAD_REPORT_WEIGHT if int(inc.is_critical_road) == 1
                    else 1.5 + float(inc.peak_depth_m)
                )
                src_tag = "witness_road"
            else:
                is_vuln = int(inc.vulnerable_target) == 1
                # A nearby witness enables reporting, without a second location
                # penalty or any guaranteed slot for a vulnerable household.
                w = subzone_boost.get(str(inc.subzone), 1.0) * (1.0 + float(inc.peak_depth_m))
                if is_vuln:
                    if str(inc.target_id) in vuln_with_nb:
                        src_tag = "neighbor_for_vulnerable"
                    else:
                        w = 0.0
                        src_tag = "unreportable_isolated_vuln"
                else:
                    src_tag = "self_or_witness"
                    if svc == "help_shelter":
                        has_window[idx] = _report_window(
                            inc, ctx.flood_curves[flood], ordinary_upper.get(inc.target_id)
                        ) is not None
            weights[idx] = w
            report_sources.append(src_tag)

        # The initial draw already gives a random order. Split primary and duplicate
        # messages within each reference tier, never by source ID, genre or ML score.
        n_dup = min(max(2, int(round(m_total * HOTSPOT_DUPLICATE_SHARE))), m_total - 1)
        tier_counts = cand_df["true_priority"].value_counts().to_dict()
        primary_counts = largest_remainder_apportion(tier_counts, m_total - n_dup)
        for tier, messages in cand_df.groupby("true_priority", sort=False):
            eligible = np.flatnonzero((weights > 0) & (svc_inc["true_priority"].to_numpy() == tier))
            if not len(eligible):
                raise ValueError(f"No eligible {svc} incident of tier {tier} in {flood}, seed {sim_seed}")
            n_primary = min(len(eligible), max(1, primary_counts[tier]))
            probs = weights[eligible] / weights[eligible].sum()
            # Weighted draws without replacement consume a variable number of
            # random values. Keep them independent of clocks, noise and other tiers.
            location_rng = np.random.default_rng(
                [int(sim_seed), _stable_flood_hash(flood), 202607, LABEL_NAMES.index(svc), int(tier)]
            )
            targets = location_rng.choice(eligible, size=n_primary, replace=False, p=probs)
            if svc == "help_shelter":
                targets = _assign_sos_households(
                    targets, weights, has_window, eligible, sos_rng
                )
            dup_probs = weights[targets] / weights[targets].sum()
            parents = rng_crowd.choice(
                n_primary, size=len(messages) - n_primary, replace=True, p=dup_probs
            )
            primaries = []
            for k, msg in enumerate(messages.itertuples()):
                duplicate = k >= n_primary
                parent_idx = int(parents[k - n_primary]) if duplicate else k
                parent = primaries[parent_idx] if duplicate else None
                inc_i = int(targets[parent_idx])
                incident = svc_inc.iloc[inc_i]
                entry = {
                    "report_id": f"REP_{next(report_ids):04d}",
                    "source_msg_id": int(msg.id),
                    "true_label": svc,
                    "true_priority": int(tier),
                    "pred_label": str(msg.pred_label),
                    "pred_priority": int(msg.pred_priority),
                    "confidence": float(msg.confidence),
                    "is_actionable_true": True,
                    "is_duplicate": int(duplicate),
                    "parent_report_id": parent["report_id"] if parent else "",
                    "bound_target_id": str(incident.target_id),
                    "bound_target_type": str(incident.target_type),
                    "bound_subzone": str(incident.subzone),
                    "bound_target_x": float(incident.target_x),
                    "bound_target_y": float(incident.target_y),
                    "report_source": report_sources[inc_i],
                    "sos_refuge_floor": ordinary_upper.get(incident.target_id) if svc == "help_shelter" else None,
                    "u_delay": float(rng_crowd.random()),
                    "u_obs_frac": float(rng_crowd.uniform(0.25, 0.70)),
                    "u_pre_obs": parent["u_pre_obs"] if parent else float(rng_crowd.random()),
                    "u_dup_gap": float(rng_crowd.random()) if duplicate else 0.0,
                }
                plan.append(entry)
                if not duplicate:
                    primaries.append(entry)

    # --- Irrelevant class: spread across time, NEVER bound to a real incident ---
    irr_df = sampled_by_class["irrelevant"]

    # Geography for ALL noise, including filtered messages. Use the scenario's
    # reference share of road messages as a proxy, then draw uniformly within
    # that location type. No prediction, flood history or eventual service.
    road_share = quotas["close_road"] / sum(quotas[svc] for svc in SERVICE_LABELS)
    for c_row in irr_df.itertuples():
        u_time = float(rng_crowd.random())
        u_delay = float(rng_crowd.random())

        if noise_rng.random() < road_share:
            r_pick = ctx.roads_gdf.iloc[int(rng_crowd.integers(len(ctx.roads_gdf)))]
            rid = int(r_pick["road_id"])
            tx, ty = ctx.road_midpoints[rid]
            t_id = f"RD_{rid:04d}"
            t_type = "road"
            t_sz = str(r_pick["subzone"])
        else:
            h_pick = households_df.iloc[int(rng_crowd.integers(len(households_df)))]
            t_id = str(h_pick["household_id"])
            t_type = "household"
            t_sz = str(h_pick["subzone"])
            tx, ty = float(h_pick["home_x"]), float(h_pick["home_y"])

        plan.append(
            {
                "report_id": f"REP_{next(report_ids):04d}",
                "source_msg_id": int(c_row.id),
                "true_label": "irrelevant",
                "true_priority": 0,
                "pred_label": str(c_row.pred_label),
                "pred_priority": int(c_row.pred_priority),
                "confidence": float(c_row.confidence),
                "is_actionable_true": False,
                "is_duplicate": 0,
                "parent_report_id": "",
                "bound_target_id": t_id,
                "bound_target_type": t_type,
                "bound_subzone": t_sz,
                "bound_target_x": tx,
                "bound_target_y": ty,
                "report_source": "social_noise",
                "u_delay": u_delay,
                "u_obs_frac": u_time,  # Reuse slot for uniform observation timestamp in [0, 885]
                "u_pre_obs": u_time,
                "u_dup_gap": 0.0,
            }
        )

    assert len(plan) == CANDIDATE_REPORTS_PER_SCENARIO
    return plan


# ------------------------------------------------------------------------------
# 4. Instantiate ML stream, Oracle stream, and Audit table for exact (offset, delay)
# ------------------------------------------------------------------------------


def materialize_event_streams(
    plan: list[dict[str, Any]],
    incidents_df: pd.DataFrame,
    delay_profile: str,
    *,
    stages: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve candidate plan against actual scenario incidents and delay profile."""
    d_min, d_max = CROWD_DELAY_PROFILES_MIN[delay_profile]
    gap_min, gap_max = DUPLICATE_REPORT_GAP_MIN_RANGE

    # Lookup map: (target_id, service_type) -> incident row
    inc_lookup: dict[tuple[str, str], Any] = {
        (str(r.target_id), str(r.service_type)): r for r in incidents_df.itertuples()
    }

    ml_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    primary_times: dict[str, tuple[int, int]] = {}  # parent_report_id -> (obs_min, rx_min)

    # Each primary precedes its duplicates, regardless of the shuffled public ID.
    for entry in plan:
        rep_id = entry["report_id"]
        true_lbl = entry["true_label"]
        pred_lbl = entry["pred_label"]
        t_id = entry["bound_target_id"]
        t_type = entry["bound_target_type"]
        t_sz = entry["bound_subzone"]
        tx = entry["bound_target_x"]
        ty = entry["bound_target_y"]
        total_delay = d_min + int(round(entry["u_delay"] * (d_max - d_min)))

        if entry["is_actionable_true"]:
            inc = inc_lookup.get((t_id, true_lbl))
            window = None if inc is None else _report_window(inc, stages, entry["sos_refuge_floor"])
            if window is None:
                # Keep the same address across offsets. Losing the reporting
                # opportunity does not remove the underlying physical incident.
                reason = "no_incident_at_offset" if inc is None else "no_sos_window_at_offset"
                audit_rows.append(
                    {
                        "report_id": rep_id,
                        "source_msg_id": entry["source_msg_id"],
                        "incident_id": "",
                        "target_id": t_id,
                        "target_type": t_type,
                        "subzone": t_sz,
                        "target_x": tx,
                        "target_y": ty,
                        "is_duplicate": entry["is_duplicate"],
                        "report_source": entry["report_source"],
                        "pre_existing": 0 if inc is None else int(inc.pre_existing),
                        "onset_minute": -1 if inc is None else int(inc.onset_minute),
                        "reportable_minute": -1,
                        "observed_minute": -1,
                        "received_minute": -1,
                        "in_window": 0,
                        "true_label": true_lbl,
                        "true_priority": entry["true_priority"],
                        "pred_label": pred_lbl,
                        "pred_priority": entry["pred_priority"],
                        "confidence": entry["confidence"],
                        "in_ml_stream": 0,
                        "in_oracle_stream": 0,
                        "outcome_ml": reason,
                        "filter_reason_ml": reason,
                        "filter_reason_oracle": reason,
                    }
                )
                continue

            if int(inc.true_priority) != entry["true_priority"]:
                raise ValueError(f"Reference priority mismatch for {rep_id} and {inc.incident_id}")
            onset, end_m = window

            if entry["is_duplicate"] == 0:
                if onset > 0:
                    obs_lag = int(round(entry["u_obs_frac"] * total_delay))
                    obs_lag = min(obs_lag, max(0, total_delay - 1))
                    obs_min = min(end_m, onset + obs_lag)
                    rx_min = max(obs_min + 1, onset + total_delay)
                else:
                    # Use the reference priority before the ML/Oracle split. A
                    # window opening later (e.g. loss of refuge) uses onset above.
                    if int(inc.true_priority) == 3:
                        max_obs = min(end_m, INITIAL_URGENT_OBSERVATION_WINDOW_MIN)
                        obs_min = int(round(entry["u_pre_obs"] * max_obs))
                    else:
                        max_obs = min(end_m, 660)
                        obs_min = int(round((entry["u_pre_obs"] ** 1.8) * max_obs))
                    rx_min = obs_min + total_delay
                primary_times[rep_id] = (obs_min, rx_min)
            else:
                parent_id = entry["parent_report_id"]
                if parent_id in primary_times:
                    p_obs, p_rx = primary_times[parent_id]
                    dup_gap = gap_min + int(round(entry["u_dup_gap"] * (gap_max - gap_min)))
                    obs_min = min(end_m, max(onset, p_obs + max(1, dup_gap // 2)))
                    rx_min = max(obs_min + 1, p_rx + dup_gap)
                else:
                    raise ValueError(f"Missing primary {parent_id} for duplicate {rep_id}")

            # Strict causal guarantee: onset <= observed <= received; NEVER clamp rx_min to 900
            assert onset <= obs_min <= rx_min, (
                f"Causal violation for {rep_id}: onset={onset}, obs={obs_min}, rx={rx_min}"
            )
            in_win = int(rx_min <= SIM_TOTAL_MINUTES)

            # Oracle always keeps true actionable reports with reference label & priority
            oracle_rows.append(
                {
                    "report_id": rep_id,
                    "observed_minute": int(obs_min),
                    "received_minute": int(rx_min),
                    "service_type": true_lbl,
                    "triage_tier": int(inc.true_priority),
                    "confidence": 1.0,
                    "target_id": t_id,
                    "target_x": tx,
                    "target_y": ty,
                    "subzone": t_sz,
                }
            )

            # TH2 (ML) filters out pred_label == irrelevant offline; emits predicted label & locked tier
            if pred_lbl == "irrelevant":
                in_ml = 0
                outcome_ml = "missed_fn"
                reason_ml = "pred_irrelevant"
            else:
                in_ml = 1
                outcome_ml = "correct" if pred_lbl == true_lbl else "misclassified"
                reason_ml = "" if in_win else "after_window"
                ml_rows.append(
                    {
                        "report_id": rep_id,
                        "observed_minute": int(obs_min),
                        "received_minute": int(rx_min),
                        "service_type": pred_lbl,
                        "triage_tier": int(entry["pred_priority"]),
                        "confidence": round(float(entry["confidence"]), 6),
                        "target_id": t_id,
                        "target_x": tx,
                        "target_y": ty,
                        "subzone": t_sz,
                    }
                )

            audit_rows.append(
                {
                    "report_id": rep_id,
                    "source_msg_id": entry["source_msg_id"],
                    "incident_id": str(inc.incident_id),
                    "target_id": t_id,
                    "target_type": t_type,
                    "subzone": t_sz,
                    "target_x": tx,
                    "target_y": ty,
                    "is_duplicate": entry["is_duplicate"],
                    "report_source": entry["report_source"],
                    "pre_existing": int(inc.pre_existing),
                    "onset_minute": int(inc.onset_minute),
                    "reportable_minute": onset,
                    "observed_minute": int(obs_min),
                    "received_minute": int(rx_min),
                    "in_window": in_win,
                    "true_label": true_lbl,
                    "true_priority": int(inc.true_priority),
                    "pred_label": pred_lbl,
                    "pred_priority": int(entry["pred_priority"]),
                    "confidence": round(float(entry["confidence"]), 6),
                    "in_ml_stream": in_ml,
                    "in_oracle_stream": 1,
                    "outcome_ml": outcome_ml,
                    "filter_reason_ml": reason_ml,
                    "filter_reason_oracle": "" if in_win else "after_window",
                }
            )
        else:
            # True irrelevant: spread over time, never creates a physical incident
            obs_min = int(round(entry["u_obs_frac"] * 885))
            rx_min = obs_min + total_delay
            in_win = int(rx_min <= SIM_TOTAL_MINUTES)

            if pred_lbl == "irrelevant":
                in_ml = 0
                outcome_ml = "filtered_tn"
                reason_ml = "pred_irrelevant"
            else:
                in_ml = 1
                outcome_ml = "false_alarm_fp"
                reason_ml = "" if in_win else "after_window"
                ml_rows.append(
                    {
                        "report_id": rep_id,
                        "observed_minute": int(obs_min),
                        "received_minute": int(rx_min),
                        "service_type": pred_lbl,
                        "triage_tier": int(entry["pred_priority"]),
                        "confidence": round(float(entry["confidence"]), 6),
                        "target_id": t_id,
                        "target_x": tx,
                        "target_y": ty,
                        "subzone": t_sz,
                    }
                )

            audit_rows.append(
                {
                    "report_id": rep_id,
                    "source_msg_id": entry["source_msg_id"],
                    "incident_id": "",
                    "target_id": t_id,
                    "target_type": t_type,
                    "subzone": t_sz,
                    "target_x": tx,
                    "target_y": ty,
                    "is_duplicate": 0,
                    "report_source": "social_noise",
                    "pre_existing": 0,
                    "onset_minute": -1,
                    "reportable_minute": -1,
                    "observed_minute": int(obs_min),
                    "received_minute": int(rx_min),
                    "in_window": in_win,
                    "true_label": "irrelevant",
                    "true_priority": 0,
                    "pred_label": pred_lbl,
                    "pred_priority": int(entry["pred_priority"]),
                    "confidence": round(float(entry["confidence"]), 6),
                    "in_ml_stream": in_ml,
                    "in_oracle_stream": 0,
                    "outcome_ml": outcome_ml,
                    "filter_reason_ml": reason_ml,
                    "filter_reason_oracle": "true_irrelevant",
                }
            )

    ml_df = pd.DataFrame(ml_rows, columns=CROWD_EVENT_COLUMNS)
    if not ml_df.empty:
        ml_df = ml_df.sort_values(
            by=["received_minute", "observed_minute", "report_id"], kind="mergesort"
        ).reset_index(drop=True)

    oracle_df = pd.DataFrame(oracle_rows, columns=CROWD_EVENT_COLUMNS)
    if not oracle_df.empty:
        oracle_df = oracle_df.sort_values(
            by=["received_minute", "observed_minute", "report_id"], kind="mergesort"
        ).reset_index(drop=True)

    audit_df = pd.DataFrame(audit_rows, columns=EVENT_AUDIT_COLUMNS)
    audit_df = audit_df.sort_values("report_id").reset_index(drop=True)
    return ml_df, oracle_df, audit_df


# ------------------------------------------------------------------------------
# Reference online Matchmaker sliding-dedup helper (for QC tests & parity with GAMA)
# ------------------------------------------------------------------------------


def simulate_online_matchmaker_dedup(
    events_df: pd.DataFrame,
    radius_m: float = CROWD_DEDUP_RADIUS_M,
    window_min: int = CROWD_DEDUP_WINDOW_MIN,
) -> tuple[list[dict[str, Any]], int]:
    """Reference implementation of TH2's online sliding-window Matchmaker deduplication.

    Merges a newly received event into an existing open entry ONLY IF:
      - same service_type
      - same target_id (NEVER merges two distinct households just because they are nearby!)
      - Euclidean distance <= radius_m (60 m)
      - received_minute - last_received_minute <= window_min (15 min)
    Updates confidence forward to max(existing, new) without retroactive changes.
    """
    ordered = events_df.sort_values(
        by=["received_minute", "observed_minute", "report_id"], kind="mergesort"
    )
    active: list[dict[str, Any]] = []
    merged_count = 0

    for row in ordered.itertuples():
        rx = int(row.received_minute)
        if rx > SIM_TOTAL_MINUTES:
            continue
        matched = None
        for item in reversed(active):
            if (
                item["service_type"] == row.service_type
                and item["target_id"] == row.target_id
                and (rx - item["last_received_minute"]) <= window_min
                and math.hypot(item["target_x"] - row.target_x, item["target_y"] - row.target_y) <= radius_m
            ):
                matched = item
                break
        if matched is not None:
            merged_count += 1
            matched["last_received_minute"] = rx
            matched["confidence"] = max(matched["confidence"], float(row.confidence))
            matched["triage_tier"] = max(matched["triage_tier"], int(row.triage_tier))
            matched["merged_report_ids"].append(str(row.report_id))
        else:
            active.append(
                {
                    "first_report_id": str(row.report_id),
                    "merged_report_ids": [str(row.report_id)],
                    "first_received_minute": rx,
                    "last_received_minute": rx,
                    "service_type": str(row.service_type),
                    "triage_tier": int(row.triage_tier),
                    "confidence": float(row.confidence),
                    "target_id": str(row.target_id),
                    "target_x": float(row.target_x),
                    "target_y": float(row.target_y),
                    "subzone": str(row.subzone),
                }
            )
    return active, merged_count


# ------------------------------------------------------------------------------
# Scenario suite generation & GAMA sync
# ------------------------------------------------------------------------------


def default_phase4_scenario_specs() -> list[dict[str, Any]]:
    """Return the complete Phase 4 scenario suite (10 core + 6 offset + 6 delay = 22 scenarios)."""
    specs: list[dict[str, Any]] = []
    # 10 core scenarios: 2 floods x 5 seeds (offset=0.0, delay=base)
    for flood in FLOOD_SCENARIOS:
        for seed in SIM_SEEDS:
            specs.append({"flood": flood, "seed": seed, "offset_m": 0.0, "delay_profile": "base"})

    # 6 datum offset sensitivity scenarios on oct2025: 3 seeds x {-0.30, +0.30}
    for seed in SENSITIVITY_SEEDS:
        for off in WATER_LEVEL_OFFSETS_M:
            if abs(off) > 1e-9:
                specs.append({"flood": "oct2025", "seed": seed, "offset_m": float(off), "delay_profile": "base"})

    # 6 delay sensitivity scenarios on oct2025: 3 seeds x {fast, slow}
    for seed in SENSITIVITY_SEEDS:
        for dprof in ("fast", "slow"):
            specs.append({"flood": "oct2025", "seed": seed, "offset_m": 0.0, "delay_profile": dprof})

    return specs


def generate_all_scenarios(
    specs: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Generate, validate, write, and sync all scenario bundles to gama_project/includes/."""
    ensure_directories()
    full_suite = specs is None
    if full_suite:
        specs = default_phase4_scenario_specs()
    if not specs:
        raise ValueError("Specify at least one scenario")

    print("=== PHASE 2.2: GENERATING SYNCHRONIZED HUE HOUSEHOLDS, INCIDENTS & CROWD STREAMS ===")
    ctx = load_hue_gis_context()

    # Cache households by sim_seed, baseline incidents by (flood, sim_seed), plans by (flood, sim_seed)
    hh_cache: dict[int, pd.DataFrame] = {}
    inc_cache: dict[tuple[str, int, float], pd.DataFrame] = {}
    plan_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}

    summary_rows: list[dict[str, Any]] = []

    for spec in specs:
        flood = str(spec["flood"])
        seed = int(spec["seed"])
        offset_m = float(spec["offset_m"])
        delay_profile = str(spec["delay_profile"])
        scen_id = scenario_name(flood, seed, offset_m, delay_profile)

        if seed not in hh_cache:
            hh_cache[seed] = generate_households(seed, ctx)
        hh_df = hh_cache[seed]

        # Baseline (offset=0.0) incidents for canonical target plan
        if (flood, seed, 0.0) not in inc_cache:
            inc_cache[(flood, seed, 0.0)] = generate_incidents(flood, 0.0, hh_df, ctx, sim_seed=seed)
        base_inc_df = inc_cache[(flood, seed, 0.0)]

        if (flood, seed) not in plan_cache:
            plan_cache[(flood, seed)] = build_candidate_report_plan(
                flood, seed, hh_df, base_inc_df, ctx
            )
        plan = plan_cache[(flood, seed)]

        # Actual incidents for this offset_m
        if (flood, seed, offset_m) not in inc_cache:
            inc_cache[(flood, seed, offset_m)] = generate_incidents(flood, offset_m, hh_df, ctx, sim_seed=seed)
        inc_df = inc_cache[(flood, seed, offset_m)]

        ml_df, oracle_df, audit_df = materialize_event_streams(
            plan, inc_df, delay_profile, stages=ctx.flood_curves[flood] + offset_m
        )

        # Write to data/gama_inputs/<scenario>/ and byte-for-byte sync to gama_project/includes/<scenario>/
        out_dir = GAMA_INPUTS_DIR / scen_id
        sync_dir = GAMA_INCLUDES_DIR / scen_id
        out_dir.mkdir(parents=True, exist_ok=True)
        sync_dir.mkdir(parents=True, exist_ok=True)

        file_map = {
            "households.csv": hh_df,
            "incidents.csv": inc_df,
            "report_links.csv": audit_df.loc[audit_df["observed_minute"] >= 0, REPORT_LINK_COLUMNS],
            "crowd_events_ml.csv": ml_df,
            "crowd_events_oracle.csv": oracle_df,
        }
        for fname, frame in file_map.items():
            src_p = out_dir / fname
            dst_p = sync_dir / fname
            frame.to_csv(src_p, index=False, encoding="utf-8", lineterminator="\n")
            shutil.copy2(src_p, dst_p)

        audit_path = EVENT_AUDIT_DIR / f"{scen_id}.csv"
        audit_df.to_csv(audit_path, index=False, encoding="utf-8", lineterminator="\n")

        # Offline diagnostics. These counts precede suppression, dispatch and service in GAMA.
        _, online_dedup_merges = simulate_online_matchmaker_dedup(ml_df)
        act_audit = audit_df[audit_df["true_label"] != "irrelevant"]
        reported_inc_ids = set(act_audit.loc[act_audit["incident_id"] != "", "incident_id"])
        n_unreported_inc = int(len(set(inc_df["incident_id"]) - reported_inc_ids))
        critical_ids = set(inc_df.loc[inc_df["is_critical_road"] == 1, "incident_id"])
        errors = audit_df.loc[
            (audit_df["in_window"] == 1) & (audit_df["outcome_ml"] == "misclassified")
        ]
        type_mismatch = (errors["target_type"] == "road") != (errors["pred_label"] == "close_road")
        # A wrong prediction can still name another potential need at the same address.
        # Only on-site assessment can establish whether a real task remains.
        alternatives = errors.merge(
            inc_df[["target_id", "service_type", "onset_minute", "end_minute"]],
            left_on=["target_id", "pred_label"], right_on=["target_id", "service_type"],
            how="inner", validate="many_to_one", suffixes=("", "_other"),
        )
        other_active = alternatives["received_minute"].between(
            alternatives["onset_minute_other"], alternatives["end_minute"]
        )

        rec = {
            "scenario": scen_id,
            "flood": flood,
            "seed": seed,
            "offset_m": offset_m,
            "delay_profile": delay_profile,
            "households": int(len(hh_df)),
            "people": int(hh_df["household_size"].sum()),
            "vulnerable_hh": int(hh_df["vulnerable"].sum()),
            "incidents_total": int(len(inc_df)),
            "incidents_pre_existing": int(inc_df["pre_existing"].sum()),
            "incidents_help_shelter": int((inc_df["service_type"] == "help_shelter").sum()),
            "incidents_deliver_supply": int((inc_df["service_type"] == "deliver_supply").sum()),
            "incidents_close_road": int((inc_df["service_type"] == "close_road").sum()),
            "incidents_inform_alert": int((inc_df["service_type"] == "inform_alert").sum()),
            "incidents_unreported": n_unreported_inc,
            "critical_roads_cut": len(critical_ids),
            "critical_roads_with_candidate_reports": len(critical_ids & reported_inc_ids),
            "candidate_reports": int(len(audit_df)),
            "ml_events": int(len(ml_df)),
            "oracle_events": int(len(oracle_df)),
            "ml_correct": int((audit_df["outcome_ml"] == "correct").sum()),
            "ml_misclassified": int((audit_df["outcome_ml"] == "misclassified").sum()),
            "ml_misclassified_in_window": len(errors),
            "ml_wrong_target_type_in_window": int(type_mismatch.sum()),
            "ml_other_potential_need_at_receipt": int(other_active.sum()),
            "ml_missed_fn": int((audit_df["outcome_ml"] == "missed_fn").sum()),
            "ml_false_alarm_fp": int((audit_df["outcome_ml"] == "false_alarm_fp").sum()),
            "ml_filtered_tn": int((audit_df["outcome_ml"] == "filtered_tn").sum()),
            "dropped_no_incident_offset": int((audit_df["outcome_ml"] == "no_incident_at_offset").sum()),
            "dropped_no_sos_window_offset": int((audit_df["outcome_ml"] == "no_sos_window_at_offset").sum()),
            "duplicate_reports_in_audit": int((audit_df["is_duplicate"] == 1).sum()),
            "online_dedup_preview_merges": int(online_dedup_merges),
            "after_window_ml": int((ml_df["received_minute"] > SIM_TOTAL_MINUTES).sum()),
            "after_window_oracle": int((oracle_df["received_minute"] > SIM_TOTAL_MINUTES).sum()),
        }
        summary_rows.append(rec)
        print(
            f"  [{scen_id:<26s}] inc={rec['incidents_total']:4d} (pre={rec['incidents_pre_existing']:4d}, "
            f"unrep={rec['incidents_unreported']:4d}) | ML={rec['ml_events']:3d} "
            f"(ok={rec['ml_correct']}, mis={rec['ml_misclassified']}, fn={rec['ml_missed_fn']}, "
            f"fp={rec['ml_false_alarm_fp']}, dup_merges~={rec['online_dedup_preview_merges']}) | "
            f"Oracle={rec['oracle_events']:3d}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = EVENT_AUDIT_DIR / "scenarios_summary.csv"
    # Regenerating a single scenario must not delete all other audit summaries.
    combined = summary_df
    if not full_suite and summary_path.exists():
        previous = pd.read_csv(summary_path)
        combined = pd.concat([previous, summary_df], ignore_index=True)
        combined = combined.drop_duplicates("scenario", keep="last")
        order = pd.unique(pd.concat([previous["scenario"], summary_df["scenario"]]))
        combined = combined.set_index("scenario").loc[order].reset_index()
    combined.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"\nGenerated & synced {len(summary_df)} scenarios -> {summary_path}")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hue households, incidents, and crowd streams")
    parser.add_argument("--flood", choices=FLOOD_SCENARIOS, default=None, help="Optional single flood scenario")
    parser.add_argument("--seed", type=int, default=None, help="Optional single simulation seed")
    parser.add_argument("--offset", type=float, default=0.0, help="Datum offset in meters")
    parser.add_argument(
        "--delay",
        choices=tuple(CROWD_DELAY_PROFILES_MIN.keys()),
        default="base",
        help="Crowd reporting delay profile",
    )
    args = parser.parse_args()
    if (args.flood is None) != (args.seed is None):
        parser.error("--flood and --seed must be supplied together")
    if args.flood is None and (args.offset != 0.0 or args.delay != "base"):
        parser.error("--offset and --delay require --flood and --seed")
    if args.flood is not None and args.seed is not None:
        specs = [{"flood": args.flood, "seed": args.seed, "offset_m": args.offset, "delay_profile": args.delay}]
    else:
        specs = None
    generate_all_scenarios(specs=specs)


if __name__ == "__main__":
    main()
