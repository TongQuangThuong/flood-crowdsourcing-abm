"""Phase 4 GAMA Headless batch runner with strict validation, counter auditing, and crash-safe resume.

Executes the locked 118-run Phase 4 experimental matrix for FloodCrowdsourcing.gaml:
  - main_core         (20 runs): oct2025 & nov2023 x 5 seeds [42,102,202,302,402] x {TH1, TH2}
  - oracle_ref        (10 runs): oct2025 & nov2023 x 5 seeds [42,102,202,302,402] x {Oracle}
  - sens_offset       (12 runs): oct2025 x 3 seeds [42,102,202] x {-0.30, +0.30} x {TH1, TH2}
  - sens_delay         (6 runs): oct2025 x 3 seeds [42,102,202] x {fast, slow} x {TH2}
  - sens_contributors (40 runs): oct2025 x 5 seeds [42,102,202,302,402] x {0, 30, 100, 140} x {TH1, TH2}
  - sens_p_accept     (30 runs): oct2025 x 5 seeds [42,102,202,302,402] x {0.4, 0.6, 1.0} x {TH1, TH2}

All Phase 4 outputs are strictly isolated from Phase 3 verification logs (`results/sim_logs/`)
and the Phase 3 manifest (`results/run_manifest.csv`).

Usage examples (from flood_crowdsourcing_sim/):
  python -m src.run_gama_batch --group trial --verify-phase3
  python -m src.run_gama_batch --group all --resume --workers 1 --memory 4096m
  python -m src.run_gama_batch --group all --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import hashlib
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CONTENT_PREP_RATE_PER_MIN,
    ECONOMIC_PRICE_BASE_YEAR,
    FALSE_ALARM_VERIFY_MIN,
    FLOOD_SCENARIOS,
    GAMA_HEADLESS_BAT,
    GAMA_HEADLESS_DIR,
    GAMA_INCLUDES_DIR,
    GAMA_MODELS_DIR,
    GAMA_VERSION,
    GAMA_WS_DIR,
    HOUSEHOLD_LOG_COLUMNS,
    INCIDENT_LOG_COLUMNS,
    JRC_CONTENT_MAX_VND_PER_M2,
    JRC_STRUCT_MAX_VND_PER_M2,
    LOCAL_PACK_MAX_HH_SIZE,
    MISSIONS_COLUMNS,
    NB_CONTRIBUTORS,
    NB_HOUSEHOLDS,
    NB_OFFICIAL_BOAT_TEAMS,
    NB_OFFICIALS,
    NB_SIMULATED_PEOPLE,
    NB_VULNERABLE_HOUSEHOLDS,
    P_ACCEPT_SERVICE,
    PHASE4_BATCH_LOG_PATH,
    PHASE4_MANIFEST_COLUMNS,
    PROJECT_ROOT,
    RUN_MANIFEST_PATH,
    RUN_MANIFEST_PHASE4_PATH,
    SENSITIVITY_CONTRIBUTORS_SEEDS,
    SENSITIVITY_CONTRIBUTORS_VALUES,
    SENSITIVITY_DELAY_PROFILES,
    SENSITIVITY_DELAY_SEEDS,
    SENSITIVITY_FLOOD,
    SENSITIVITY_OFFSET_SEEDS,
    SENSITIVITY_P_ACCEPT_SEEDS,
    SENSITIVITY_P_ACCEPT_VALUES,
    SIM_LOG_FILENAMES,
    SIM_LOG_ROWS,
    SIM_LOGS_DIR,
    SIM_LOGS_PHASE4_DIR,
    SIM_SEEDS,
    SIM_STEP_MINUTES,
    SIM_TOTAL_MINUTES,
    SIM_TOTAL_STEPS,
    SUBZONES,
    TIMESERIES_COLUMNS,
    VOLUNTEER_PREP_RATE_BONUS_PER_MIN,
    WATER_LEVEL_OFFSETS_M,
    ZONE_SUMMARY_COLUMNS,
    phase4_run_id,
    scenario_name,
)
from src.gama_model import ENTRY_POINT, model_sha256_lf

DECLARED_HEADLESS_MONITORS: tuple[str, ...] = (
    "cycle_done",
    "danger_person_minutes",
    "total_econ_damage_bvnd",
    "wall_elapsed_s",
)

REPORT_COUNTER_NAMES: tuple[str, ...] = (
    "reports_emitted_obs",
    "reports_suppressed_obs",
    "reports_received",
    "reports_after_window",
    "reports_dedup_merged",
)

GROUP_ORDER: tuple[str, ...] = (
    "main_core",
    "oracle_ref",
    "sens_offset",
    "sens_delay",
    "sens_contributors",
    "sens_p_accept",
)

CLI_GROUPS: tuple[str, ...] = (
    "trial",
    "main_core",
    "oracle_ref",
    "baseline",
    "sens_offset",
    "sens_delay",
    "sens_contributors",
    "sens_p_accept",
    "sensitivity",
    "all",
)

PHASE3_TRIAL_SCENARIO: str = "oct2025_s42_offp00_base"
PHASE3_TRIAL_MODES: tuple[str, ...] = ("case1_official_only", "with_cs_ml")

_MANIFEST_LOCK = threading.Lock()


@dataclass(frozen=True)
class RunSpec:
    """Immutable specification for one GAMA Headless simulation run."""

    run_id: str
    experiment_group: str
    sim_mode: str
    flood_scenario: str
    sim_seed: int
    water_level_offset_m: float
    delay_profile: str
    scenario_dir: str
    nb_households: int = NB_HOUSEHOLDS
    nb_officials: int = NB_OFFICIALS
    nb_official_boats: int = NB_OFFICIAL_BOAT_TEAMS
    nb_contributors: int = NB_CONTRIBUTORS
    p_accept_service: float = P_ACCEPT_SERVICE
    enable_crowd_channel: bool = True
    light_display_mode: bool = False
    content_prep_rate_per_min: float = CONTENT_PREP_RATE_PER_MIN
    enable_local_packing: bool = True
    local_pack_max_hh_size: int = LOCAL_PACK_MAX_HH_SIZE

    def output_dir_path(self, logs_root: Path = SIM_LOGS_PHASE4_DIR) -> Path:
        return logs_root / self.run_id

    def output_dir_manifest_rel(self, logs_root: Path = SIM_LOGS_PHASE4_DIR) -> str:
        out_path = self.output_dir_path(logs_root).resolve()
        try:
            return out_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return out_path.as_posix()

    def output_dir_for_gama(self, logs_root: Path = SIM_LOGS_PHASE4_DIR) -> str:
        """Relative POSIX path from gama_project/models/ (matches FloodCrowdsourcing.gaml convention)."""
        out_path = self.output_dir_path(logs_root).resolve()
        try:
            return os.path.relpath(out_path, GAMA_MODELS_DIR.resolve()).replace("\\", "/")
        except ValueError:
            return out_path.as_posix()

    def inputs_dir_manifest_rel(self, includes_dir: Path = GAMA_INCLUDES_DIR) -> str:
        in_path = (includes_dir / self.scenario_dir).resolve()
        try:
            return in_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return in_path.as_posix()

    @property
    def crowd_active(self) -> bool:
        return self.sim_mode != "case1_official_only" and self.enable_crowd_channel


def _make_spec(
    experiment_group: str,
    flood: str,
    seed: int,
    sim_mode: str,
    offset_m: float = 0.0,
    delay_profile: str = "base",
    nb_contributors: int = NB_CONTRIBUTORS,
    p_accept_service: float = P_ACCEPT_SERVICE,
    enable_crowd_channel: bool = True,
) -> RunSpec:
    scen = scenario_name(flood, seed, offset_m, delay_profile)
    rid = phase4_run_id(
        flood=flood,
        seed=seed,
        sim_mode=sim_mode,
        offset_m=offset_m,
        delay_profile=delay_profile,
        nb_contributors=nb_contributors,
        p_accept_service=p_accept_service,
        enable_crowd_channel=enable_crowd_channel,
    )
    return RunSpec(
        run_id=rid,
        experiment_group=experiment_group,
        sim_mode=sim_mode,
        flood_scenario=flood,
        sim_seed=int(seed),
        water_level_offset_m=float(offset_m),
        delay_profile=delay_profile,
        scenario_dir=scen,
        nb_contributors=int(nb_contributors),
        p_accept_service=float(p_accept_service),
        enable_crowd_channel=bool(enable_crowd_channel),
    )


def build_phase4_matrix() -> list[RunSpec]:
    """Build the locked 118-run Phase 4 experimental matrix (Method B: 30 baseline + 88 sensitivity)."""
    specs: list[RunSpec] = []

    # 1. main_core (20 runs): 2 floods x 5 seeds x {TH1, TH2}
    for flood in FLOOD_SCENARIOS:
        for seed in SIM_SEEDS:
            for mode in ("case1_official_only", "with_cs_ml"):
                specs.append(_make_spec("main_core", flood, seed, mode))

    # 2. oracle_ref (10 runs): 2 floods x 5 seeds x {Oracle}
    for flood in FLOOD_SCENARIOS:
        for seed in SIM_SEEDS:
            specs.append(_make_spec("oracle_ref", flood, seed, "with_cs_oracle"))

    # 3. sens_offset (12 runs): oct2025 x 3 seeds x {-0.30, +0.30} x {TH1, TH2} (0.0 reused from main_core)
    for offset_m in WATER_LEVEL_OFFSETS_M:
        if math.isclose(offset_m, 0.0, abs_tol=1e-9):
            continue
        for seed in SENSITIVITY_OFFSET_SEEDS:
            for mode in ("case1_official_only", "with_cs_ml"):
                specs.append(_make_spec("sens_offset", SENSITIVITY_FLOOD, seed, mode, offset_m=offset_m))

    # 4. sens_delay (6 runs): oct2025 x 3 seeds x {fast, slow} x {TH2} (base & TH1 reused from main_core)
    for delay_profile in SENSITIVITY_DELAY_PROFILES:
        if delay_profile == "base":
            continue
        for seed in SENSITIVITY_DELAY_SEEDS:
            specs.append(_make_spec("sens_delay", SENSITIVITY_FLOOD, seed, "with_cs_ml", delay_profile=delay_profile))

    # 5. sens_contributors (40 runs): oct2025 x 5 seeds x {0, 30, 100, 140} x {TH1, TH2} (60 reused)
    for nb_c in SENSITIVITY_CONTRIBUTORS_VALUES:
        if nb_c == NB_CONTRIBUTORS:
            continue
        for seed in SENSITIVITY_CONTRIBUTORS_SEEDS:
            for mode in ("case1_official_only", "with_cs_ml"):
                specs.append(_make_spec("sens_contributors", SENSITIVITY_FLOOD, seed, mode, nb_contributors=nb_c))

    # 6. sens_p_accept (30 runs): oct2025 x 5 seeds x {0.4, 0.6, 1.0} x {TH1, TH2} (0.8 reused)
    for p_acc in SENSITIVITY_P_ACCEPT_VALUES:
        if math.isclose(p_acc, P_ACCEPT_SERVICE, abs_tol=1e-9):
            continue
        for seed in SENSITIVITY_P_ACCEPT_SEEDS:
            for mode in ("case1_official_only", "with_cs_ml"):
                specs.append(_make_spec("sens_p_accept", SENSITIVITY_FLOOD, seed, mode, p_accept_service=p_acc))

    run_ids = [s.run_id for s in specs]
    if len(run_ids) != len(set(run_ids)):
        raise AssertionError("Duplicate run_id generated in Phase 4 matrix.")
    if len(specs) != 118:
        raise AssertionError(f"Expected 118 runs in Phase 4 matrix, got {len(specs)}.")
    return specs


def select_specs(group: str, run_ids: list[str] | None = None) -> list[RunSpec]:
    """Filter the 118-run Phase 4 matrix by group name and optional explicit run_id list."""
    if group not in CLI_GROUPS:
        raise ValueError(f"Unsupported group '{group}'. Choose from: {CLI_GROUPS}")
    matrix = build_phase4_matrix()
    by_id = {s.run_id: s for s in matrix}

    if run_ids:
        missing = [rid for rid in run_ids if rid not in by_id]
        if missing:
            raise ValueError(f"Unknown run_id(s): {missing}")
        return [by_id[rid] for rid in run_ids]

    if group == "trial":
        trial_ids = [
            phase4_run_id("oct2025", 42, mode) for mode in PHASE3_TRIAL_MODES
        ]
        return [by_id[rid] for rid in trial_ids]
    if group == "baseline":
        return [s for s in matrix if s.experiment_group in ("main_core", "oracle_ref")]
    if group == "sensitivity":
        return [
            s
            for s in matrix
            if s.experiment_group in ("sens_offset", "sens_delay", "sens_contributors", "sens_p_accept")
        ]
    if group == "all":
        return matrix
    return [s for s in matrix if s.experiment_group == group]


def _guard_phase3_isolation(logs_root: Path, manifest_path: Path) -> None:
    """Structurally prevent overwriting Phase 3 verification logs or manifest."""
    p3_logs = SIM_LOGS_DIR.resolve()
    p4_logs = logs_root.resolve()
    if p4_logs == p3_logs or p3_logs in p4_logs.parents:
        raise ValueError(f"Refusing to write Phase 4 logs inside Phase 3 directory: {p4_logs}")
    if manifest_path.resolve() == RUN_MANIFEST_PATH.resolve():
        raise ValueError(f"Refusing to overwrite Phase 3 manifest: {manifest_path}")


@functools.lru_cache(maxsize=64)
def compute_inputs_sha256(
    flood_scenario: str,
    scenario_dir: str,
    includes_dir: Path = GAMA_INCLUDES_DIR,
) -> str:
    """Deterministic SHA-256 over shared GIS layers, flood curve/bulletins, and scenario CSVs."""
    root = includes_dir.resolve()
    files: list[Path] = []

    # Shared GIS layers in includes/
    gis_required = ["gis_metadata.json", "dem.asc", "dem.prj"]
    for fname in gis_required:
        p = root / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing GIS input: {p}")
        files.append(p)
    for stem in ("river", "roads", "buildings", "rescue_centers"):
        shp_files = sorted(root.glob(f"{stem}.*"))
        if not any(p.suffix.lower() == ".shp" for p in shp_files):
            raise FileNotFoundError(f"Missing GIS shapefile layer: {root / (stem + '.shp')}")
        files.extend(p for p in shp_files if p.is_file())

    # Flood-level shared CSVs
    for fname in (f"flood_curve_{flood_scenario}.csv", f"official_bulletins_{flood_scenario}.csv"):
        p = root / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing flood input: {p}")
        files.append(p)

    # Scenario CSVs
    scen_path = root / scenario_dir
    for fname in (
        "households.csv",
        "incidents.csv",
        "report_links.csv",
        "crowd_events_ml.csv",
        "crowd_events_oracle.csv",
    ):
        p = scen_path / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing scenario input: {p}")
        files.append(p)

    unique_sorted = sorted({p.resolve() for p in files}, key=lambda x: x.relative_to(root).as_posix())
    digest = hashlib.sha256()
    for p in unique_sorted:
        rel = p.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8") + b"\0")
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def build_headless_xml(
    spec: RunSpec,
    output_dir_gama: str,
    model_path: Path = ENTRY_POINT,
    experiment_name: str = "Headless_Eval",
    final_step: int = SIM_TOTAL_STEPS + 1,
    framerate: int = 1,
    include_global_counters: bool = False,
) -> str:
    """Build a GAMA Headless XML experiment plan matching GAMA 2025.06.4 schema.

    Note: GAMA 2025.06.4 RichExperiment.getRichOutput resolves only outputs declared in
    the experiment's `output {}` block; requesting undeclared global variables raises
    `Output unresolved`. Set `include_global_counters=True` only when running an
    experiment that explicitly declares the 5 report counter monitors.
    """
    root = ET.Element("Experiment_plan")
    sim = ET.SubElement(
        root,
        "Simulation",
        attrib={
            "id": "1",
            "seed": "1.0",
            "sourcePath": str(model_path.resolve()),
            "finalStep": str(final_step),
            "experiment": experiment_name,
        },
    )

    params = ET.SubElement(sim, "Parameters")
    param_items: list[tuple[str, str, str]] = [
        ("sim_mode", "STRING", spec.sim_mode),
        ("flood_scenario", "STRING", spec.flood_scenario),
        ("sim_seed", "INT", str(spec.sim_seed)),
        ("water_level_offset_m", "FLOAT", f"{spec.water_level_offset_m:.4f}"),
        ("delay_profile", "STRING", spec.delay_profile),
        ("scenario_dir", "STRING", spec.scenario_dir),
        ("enable_crowd_channel", "BOOLEAN", "true" if spec.enable_crowd_channel else "false"),
        ("enable_local_packing", "BOOLEAN", "true" if spec.enable_local_packing else "false"),
        ("CONTENT_PREP_RATE_PER_MIN", "FLOAT", f"{spec.content_prep_rate_per_min:.6f}"),
        ("crowd_events_override", "STRING", ""),
        ("nb_households", "INT", str(spec.nb_households)),
        ("nb_officials", "INT", str(spec.nb_officials)),
        ("nb_official_boats", "INT", str(spec.nb_official_boats)),
        ("nb_contributors", "INT", str(spec.nb_contributors)),
        ("p_accept_service", "FLOAT", f"{spec.p_accept_service:.4f}"),
        ("run_id", "STRING", spec.run_id),
        ("output_dir", "STRING", output_dir_gama),
        ("write_logs", "BOOLEAN", "true"),
        ("max_cycles", "INT", str(SIM_TOTAL_STEPS)),
        ("light_display_mode", "BOOLEAN", "true" if spec.light_display_mode else "false"),
    ]
    for name, ptype, value in param_items:
        ET.SubElement(
            params,
            "Parameter",
            attrib={"name": name, "var": name, "type": ptype, "value": value},
        )

    outputs = ET.SubElement(sim, "Outputs")
    output_names = (
        (*DECLARED_HEADLESS_MONITORS, *REPORT_COUNTER_NAMES)
        if include_global_counters
        else DECLARED_HEADLESS_MONITORS
    )
    for idx, name in enumerate(output_names):
        ET.SubElement(
            outputs,
            "Output",
            attrib={"id": str(idx), "name": name, "framerate": str(framerate)},
        )

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    txt = raw.strip()
    if not txt or txt.lower() in {"nil", "null", "none", "nan"}:
        return None
    try:
        return int(txt)
    except ValueError:
        try:
            fval = float(txt)
            if math.isfinite(fval) and abs(fval - round(fval)) < 1e-9:
                return int(round(fval))
        except ValueError:
            return None
    return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    txt = raw.strip()
    if not txt or txt.lower() in {"nil", "null", "none", "nan"}:
        return None
    try:
        val = float(txt)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_headless_xml_outputs(headless_out_dir: Path) -> dict[str, Any]:
    """Parse final step variables from GAMA Headless simulation-outputs*.xml."""
    xml_candidates = sorted(headless_out_dir.glob("simulation-outputs*.xml"))
    if not xml_candidates:
        return {
            "xml_found": False,
            "xml_path": None,
            "final_step_id": None,
            "raw_vars": {},
            "monitors": {},
            "report_counters": None,
            "missing_report_counters": list(REPORT_COUNTER_NAMES),
        }

    xml_path = xml_candidates[0]
    tree = ET.parse(xml_path)
    root = tree.getroot()
    steps = root.findall(".//Step")
    if not steps:
        return {
            "xml_found": True,
            "xml_path": str(xml_path),
            "final_step_id": None,
            "raw_vars": {},
            "monitors": {},
            "report_counters": None,
            "missing_report_counters": list(REPORT_COUNTER_NAMES),
        }

    # Prefer the last step where cycle_done == SIM_TOTAL_STEPS; otherwise take the very last step.
    chosen_step = steps[-1]
    for st in reversed(steps):
        var_map = {v.attrib.get("name", ""): (v.attrib.get("value") if "value" in v.attrib else (v.text or "")) for v in st.findall("Variable")}
        if _parse_optional_int(var_map.get("cycle_done")) == SIM_TOTAL_STEPS:
            chosen_step = st
            break

    raw_vars: dict[str, str] = {}
    for var_el in chosen_step.findall("Variable"):
        vname = var_el.attrib.get("name", "")
        vval = var_el.attrib.get("value") if "value" in var_el.attrib else (var_el.text or "")
        raw_vars[vname] = vval.strip()

    monitors = {
        "cycle_done": _parse_optional_int(raw_vars.get("cycle_done")),
        "danger_person_minutes": _parse_optional_float(raw_vars.get("danger_person_minutes")),
        "total_econ_damage_bvnd": _parse_optional_float(raw_vars.get("total_econ_damage_bvnd")),
        "wall_elapsed_s": _parse_optional_float(raw_vars.get("wall_elapsed_s")),
    }

    parsed_counters: dict[str, int] = {}
    missing_counters: list[str] = []
    for cname in REPORT_COUNTER_NAMES:
        val = _parse_optional_int(raw_vars.get(cname))
        if val is None:
            missing_counters.append(cname)
        else:
            parsed_counters[cname] = val

    return {
        "xml_found": True,
        "xml_path": str(xml_path),
        "final_step_id": _parse_optional_int(chosen_step.attrib.get("id")),
        "raw_vars": raw_vars,
        "monitors": monitors,
        "report_counters": parsed_counters if not missing_counters else None,
        "missing_report_counters": missing_counters,
    }


def reconstruct_report_counters(
    spec: RunSpec,
    missions_df: pd.DataFrame,
    includes_dir: Path = GAMA_INCLUDES_DIR,
) -> dict[str, Any]:
    """Reconstruct GAMA's 5 internal report counters from missions.csv and locked scenario inputs.

    Accounts for crowd reports merged into missions created by patrol_discovery,
    official_bulletin, or field_discovery, not only crowd_ml / crowd_oracle rows.
    """
    crowd_sources = {"crowd_ml", "crowd_oracle"}

    if not spec.crowd_active:
        non_empty_rep_rows = int((missions_df["report_ids"] != "").sum())
        dedup_sum = int(missions_df["dedup_count"].sum())
        if non_empty_rep_rows != 0 or dedup_sum != 0:
            raise ValueError(
                f"{spec.run_id}: crowd channel inactive but found report_ids rows={non_empty_rep_rows}, "
                f"dedup_sum={dedup_sum}."
            )
        return {
            "reports_emitted_obs": 0,
            "reports_suppressed_obs": 0,
            "reports_received": 0,
            "reports_after_window": 0,
            "reports_dedup_merged": 0,
            "reports_merged_into_non_crowd": 0,
            "input_stream_rows": 0,
            "exact_after_window_known": True,
            "ambiguous_after_window_ids": [],
        }

    scen_path = includes_dir / spec.scenario_dir
    stream_file = "crowd_events_oracle.csv" if spec.sim_mode == "with_cs_oracle" else "crowd_events_ml.csv"
    ce = pd.read_csv(scen_path / stream_file, keep_default_na=False)
    rl = pd.read_csv(scen_path / "report_links.csv", keep_default_na=False).set_index("report_id")
    ce_idx = ce.set_index("report_id")

    all_tokens: list[str] = []
    merged_into_non_crowd = 0
    for row in missions_df.itertuples():
        tokens = [tok for tok in str(row.report_ids).split(";") if tok]
        d_cnt = int(row.dedup_count)
        is_crowd_src = row.source in crowd_sources
        expected_len = d_cnt + 1 if is_crowd_src else d_cnt
        if len(tokens) != expected_len:
            raise ValueError(
                f"{spec.run_id} {row.mission_id}: report_ids count ({len(tokens)}) != expected ({expected_len}) "
                f"for source={row.source}, dedup_count={d_cnt}."
            )
        if not is_crowd_src:
            merged_into_non_crowd += d_cnt
        for tok in tokens:
            if tok not in ce_idx.index:
                raise ValueError(f"{spec.run_id} {row.mission_id}: unknown report_id {tok} not in {stream_file}.")
            in_row = ce_idx.loc[tok]
            if str(in_row["target_id"]) != str(row.target_id):
                raise ValueError(
                    f"{spec.run_id} {row.mission_id}: report {tok} target {in_row['target_id']} != {row.target_id}."
                )
            if str(in_row["service_type"]) != str(row.requested_service):
                raise ValueError(
                    f"{spec.run_id} {row.mission_id}: report {tok} service {in_row['service_type']} != {row.requested_service}."
                )
            if int(in_row["received_minute"]) > SIM_TOTAL_MINUTES:
                raise ValueError(
                    f"{spec.run_id} {row.mission_id}: after-window report {tok} (rx={in_row['received_minute']}) "
                    "was unexpectedly ingested into Matchmaker."
                )
        all_tokens.extend(tokens)

    if len(all_tokens) != len(set(all_tokens)):
        raise ValueError(f"{spec.run_id}: duplicate report_id found across missions.csv.")

    reports_received = len(all_tokens)
    reports_dedup_merged = int(missions_df["dedup_count"].sum())
    crowd_missions_created = int(missions_df["source"].isin(crowd_sources).sum())
    if crowd_missions_created + reports_dedup_merged != reports_received:
        raise ValueError(
            f"{spec.run_id}: accounting identity failed: crowd_missions({crowd_missions_created}) "
            f"+ dedup({reports_dedup_merged}) != reports_received({reports_received})."
        )

    after_win_df = ce[ce["received_minute"].astype(int) > SIM_TOTAL_MINUTES]
    reports_after_window = 0
    ambiguous_after_window: list[str] = []
    for row in after_win_df.itertuples():
        obs_min = int(row.observed_minute)
        if obs_min > SIM_TOTAL_MINUTES:
            # Never reaches obs check before minute 900.
            ambiguous_after_window.append(str(row.report_id))
            continue
        linked_inc = str(rl.loc[row.report_id, "incident_id"]) if row.report_id in rl.index else ""
        if linked_inc == "":
            # Noise reports with blank incident_id are unconditionally emitted at observed_minute.
            reports_after_window += 1
        else:
            ambiguous_after_window.append(str(row.report_id))

    exact_after_window_known = len(ambiguous_after_window) == 0
    reports_emitted_obs = reports_received + reports_after_window
    reports_suppressed_obs = len(ce) - reports_emitted_obs
    if reports_suppressed_obs < 0:
        raise ValueError(f"{spec.run_id}: negative reports_suppressed_obs ({reports_suppressed_obs}).")

    return {
        "reports_emitted_obs": int(reports_emitted_obs),
        "reports_suppressed_obs": int(reports_suppressed_obs),
        "reports_received": int(reports_received),
        "reports_after_window": int(reports_after_window),
        "reports_dedup_merged": int(reports_dedup_merged),
        "reports_merged_into_non_crowd": int(merged_into_non_crowd),
        "input_stream_rows": int(len(ce)),
        "exact_after_window_known": exact_after_window_known,
        "ambiguous_after_window_ids": ambiguous_after_window,
    }


def validate_run_outputs(
    spec: RunSpec,
    out_dir: Path,
    includes_dir: Path = GAMA_INCLUDES_DIR,
    xml_counters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate all 5 CSV outputs, conservation laws, causality, and 5 report counters for one run."""
    for fname in SIM_LOG_FILENAMES:
        fpath = out_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"{spec.run_id}: missing or empty log file {fpath}")

    ts = pd.read_csv(out_dir / "timeseries.csv")
    ms = pd.read_csv(out_dir / "missions.csv", keep_default_na=False)
    zs = pd.read_csv(out_dir / "zone_summary.csv")
    inc = pd.read_csv(out_dir / "incident_log.csv")
    hh = pd.read_csv(out_dir / "household_log.csv")

    # 1. Exact column schemas & 301 ticks
    if list(ts.columns) != TIMESERIES_COLUMNS:
        raise ValueError(f"{spec.run_id}: timeseries.csv column mismatch.")
    if list(ms.columns) != MISSIONS_COLUMNS:
        raise ValueError(f"{spec.run_id}: missions.csv column mismatch.")
    if list(zs.columns) != ZONE_SUMMARY_COLUMNS:
        raise ValueError(f"{spec.run_id}: zone_summary.csv column mismatch.")
    if list(inc.columns) != INCIDENT_LOG_COLUMNS:
        raise ValueError(f"{spec.run_id}: incident_log.csv column mismatch.")
    if list(hh.columns) != HOUSEHOLD_LOG_COLUMNS:
        raise ValueError(f"{spec.run_id}: household_log.csv column mismatch.")

    if len(ts) != SIM_LOG_ROWS:
        raise ValueError(f"{spec.run_id}: expected {SIM_LOG_ROWS} timeseries rows, got {len(ts)}.")
    if ts["cycle"].tolist() != list(range(SIM_LOG_ROWS)):
        raise ValueError(f"{spec.run_id}: invalid cycle sequence in timeseries.csv.")
    if ts["minute"].tolist() != list(range(0, SIM_TOTAL_MINUTES + 1, SIM_STEP_MINUTES)):
        raise ValueError(f"{spec.run_id}: invalid minute sequence in timeseries.csv.")
    if set(zs["subzone"]) != set(SUBZONES) or len(zs) != len(SUBZONES):
        raise ValueError(f"{spec.run_id}: invalid subzones in zone_summary.csv.")

    # 2. Exact 300-interval danger_person_minutes accumulation
    if float(ts["danger_person_minutes"].iloc[0]) != 0.0:
        raise ValueError(f"{spec.run_id}: danger_person_minutes[0] != 0.")
    dpm_diff = ts["danger_person_minutes"].diff().dropna().to_numpy()
    expected_diff = float(SIM_STEP_MINUTES) * ts["stranded_danger_people"].iloc[:-1].to_numpy()
    if not np.allclose(dpm_diff, expected_diff, atol=1e-4):
        raise ValueError(f"{spec.run_id}: danger_person_minutes accumulation mismatch.")

    # 3. Four mutually exclusive safety states sum to 100% (3,656 people)
    if not np.allclose(ts["safe_pct"], ts["sheltered_pct"] + ts["safe_at_home_pct"], atol=2e-4):
        raise ValueError(f"{spec.run_id}: safe_pct != sheltered_pct + safe_at_home_pct.")
    four_sum = (
        ts["sheltered_pct"] + ts["safe_at_home_pct"] + ts["pending_pct"] + ts["stranded_danger_pct"]
    )
    if not np.allclose(four_sum, 100.0, atol=5e-4):
        raise ValueError(f"{spec.run_id}: 4 safety states do not sum to 100%.")
    if not ((ts["stranded_danger_people"] >= 0) & (ts["stranded_danger_people"] <= NB_SIMULATED_PEOPLE)).all():
        raise ValueError(f"{spec.run_id}: stranded_danger_people out of [0, {NB_SIMULATED_PEOPLE}].")

    # 4. Monotonic damages & exact content conservation
    if not (ts["struct_damage_bvnd"].diff().dropna() >= -1e-9).all():
        raise ValueError(f"{spec.run_id}: struct_damage_bvnd decreased.")
    if not (ts["movable_damage_bvnd"].diff().dropna() >= -1e-9).all():
        raise ValueError(f"{spec.run_id}: movable_damage_bvnd decreased.")
    if not np.allclose(
        ts["total_econ_damage_bvnd"], ts["struct_damage_bvnd"] + ts["movable_damage_bvnd"], atol=5e-6
    ):
        raise ValueError(f"{spec.run_id}: total_econ_damage != struct + movable.")
    if not np.allclose(
        ts["movable_damage_bvnd"] + ts["movable_saved_bvnd"], 0.5 * ts["struct_damage_bvnd"], atol=5e-6
    ):
        raise ValueError(f"{spec.run_id}: movable_damage + movable_saved != 0.5 * struct_damage.")
    if float(ts["movable_saved_bvnd"].iloc[0]) != 0.0:
        raise ValueError(f"{spec.run_id}: movable_saved_bvnd[0] != 0.")

    # 5. Zone reconciliation
    if int(zs["households"].sum()) != NB_HOUSEHOLDS:
        raise ValueError(f"{spec.run_id}: zone households sum != {NB_HOUSEHOLDS}.")
    if int(zs["people"].sum()) != NB_SIMULATED_PEOPLE:
        raise ValueError(f"{spec.run_id}: zone people sum != {NB_SIMULATED_PEOPLE}.")
    if int(zs["vulnerable_hh_total"].sum()) != NB_VULNERABLE_HOUSEHOLDS:
        raise ValueError(f"{spec.run_id}: zone vulnerable_hh_total sum != {NB_VULNERABLE_HOUSEHOLDS}.")
    z_pop = (
        zs["sheltered_people"] + zs["safe_at_home_people"] + zs["pending_people"] + zs["stranded_danger_people"]
    )
    if not (z_pop == zs["people"]).all():
        raise ValueError(f"{spec.run_id}: zone population states mismatch.")
    if not math.isclose(float(zs["danger_person_minutes"].sum()), float(ts["danger_person_minutes"].iloc[-1]), abs_tol=0.1):
        raise ValueError(f"{spec.run_id}: zone DPM sum != final timeseries DPM.")
    for col in ("struct_damage_bvnd", "movable_damage_bvnd", "movable_saved_bvnd"):
        if not math.isclose(float(zs[col].sum()), float(ts[col].iloc[-1]), abs_tol=1e-4):
            raise ValueError(f"{spec.run_id}: zone {col} sum != final timeseries {col}.")
    if not np.allclose(zs["initial_struct_damage_bvnd"] + zs["window_struct_damage_bvnd"], zs["struct_damage_bvnd"], atol=5e-6):
        raise ValueError(f"{spec.run_id}: initial + window struct damage mismatch.")
    if not np.allclose(zs["initial_movable_damage_bvnd"] + zs["window_movable_damage_bvnd"], zs["movable_damage_bvnd"], atol=5e-6):
        raise ValueError(f"{spec.run_id}: initial + window movable damage mismatch.")

    # 6. Mission accounting, causality & mode isolation
    if not ms["mission_id"].is_unique:
        raise ValueError(f"{spec.run_id}: duplicate mission_id.")
    comp = ms[ms["status"] == "completed"]
    non_comp = ms[ms["status"] != "completed"]
    if not (comp["served_service"] != "").all() or not (comp["served_incident_id"] != "").all():
        raise ValueError(f"{spec.run_id}: completed mission missing served_service or served_incident_id.")
    if not comp["served_incident_id"].is_unique:
        raise ValueError(f"{spec.run_id}: incident credited more than once in missions.csv.")
    if not (non_comp["served_service"] == "").all() or not (non_comp["served_incident_id"] == "").all():
        raise ValueError(f"{spec.run_id}: non-completed mission has non-empty served fields.")

    if int(ts["services_created"].iloc[-1]) != len(ms):
        raise ValueError(f"{spec.run_id}: services_created != len(missions).")
    if int(ts["services_completed"].iloc[-1]) != len(comp):
        raise ValueError(f"{spec.run_id}: services_completed != completed missions.")
    if int(ts["false_alarm_trips"].iloc[-1]) != int((ms["site_action"] == "verify_empty").sum()):
        raise ValueError(f"{spec.run_id}: false_alarm_trips mismatch.")
    if int(ts["misclassified_handled"].iloc[-1]) != int(((ms["site_action"] == "switch") & (ms["status"] == "completed")).sum()):
        raise ValueError(f"{spec.run_id}: misclassified_handled mismatch.")

    # Mode isolation checks
    if not spec.crowd_active:
        if ms["source"].isin(["crowd_ml", "crowd_oracle"]).any():
            raise ValueError(f"{spec.run_id}: crowd mission found when crowd channel is inactive.")
    elif spec.sim_mode == "with_cs_ml":
        if (ms["source"] == "crowd_oracle").any():
            raise ValueError(f"{spec.run_id}: crowd_oracle mission found in with_cs_ml.")
    elif spec.sim_mode == "with_cs_oracle":
        if (ms["source"] == "crowd_ml").any():
            raise ValueError(f"{spec.run_id}: crowd_ml mission found in with_cs_oracle.")

    if spec.nb_contributors == 0 and (ms["assigned_team_type"] == "contributor").any():
        raise ValueError(f"{spec.run_id}: contributor assigned when nb_contributors == 0.")

    # Causal timestamps on every mission
    if not (ms["received_min"].astype(int) <= SIM_TOTAL_MINUTES).all():
        raise ValueError(f"{spec.run_id}: mission received_min > {SIM_TOTAL_MINUTES}.")
    if not (ms["created_min"].astype(int) >= ms["received_min"].astype(int)).all():
        raise ValueError(f"{spec.run_id}: mission created_min < received_min.")
    for r in ms.itertuples():
        c_min = int(r.created_min)
        if (r.last_arrived_min == "") != (r.arrived_min == ""):
            raise ValueError(f"{spec.run_id} {r.mission_id}: arrived_min / last_arrived_min presence mismatch.")
        if r.dispatched_min != "" and int(r.dispatched_min) < c_min:
            raise ValueError(f"{spec.run_id} {r.mission_id}: dispatched_min < created_min.")
        if r.arrived_min != "":
            if r.dispatched_min == "" or int(r.arrived_min) < int(r.dispatched_min) + SIM_STEP_MINUTES:
                raise ValueError(f"{spec.run_id} {r.mission_id}: arrived_min causality violation.")
            if int(r.last_arrived_min) < int(r.arrived_min):
                raise ValueError(f"{spec.run_id} {r.mission_id}: last_arrived_min < arrived_min.")
        if r.completed_min != "":
            if int(r.completed_min) < c_min:
                raise ValueError(f"{spec.run_id} {r.mission_id}: completed_min < created_min.")
            if r.last_arrived_min != "" and int(r.completed_min) < int(r.last_arrived_min):
                raise ValueError(f"{spec.run_id} {r.mission_id}: completed_min < last_arrived_min.")
            if r.site_action == "verify_empty":
                if int(r.completed_min) - int(r.last_arrived_min) != FALSE_ALARM_VERIFY_MIN:
                    raise ValueError(f"{spec.run_id} {r.mission_id}: verify_empty duration != {FALSE_ALARM_VERIFY_MIN}.")

    # 7. Household & incident log reconciliation with scenario inputs
    scen_path = includes_dir / spec.scenario_dir
    homes_in = pd.read_csv(scen_path / "households.csv")
    incs_in = pd.read_csv(scen_path / "incidents.csv")
    if not hh["household_id"].is_unique or set(hh["household_id"]) != set(homes_in["household_id"]):
        raise ValueError(f"{spec.run_id}: household_log IDs do not match scenario households.csv.")
    if not inc["incident_id"].is_unique or set(inc["incident_id"]) != set(incs_in["incident_id"]):
        raise ValueError(f"{spec.run_id}: incident_log IDs do not match scenario incidents.csv.")
    if not math.isclose(float(hh["danger_person_minutes"].sum()), float(ts["danger_person_minutes"].iloc[-1]), abs_tol=0.1):
        raise ValueError(f"{spec.run_id}: household_log DPM sum != timeseries DPM.")
    resolved_inc_ids = set(inc.loc[inc["resolved_min"].notna(), "incident_id"])
    served_inc_ids = set(comp["served_incident_id"])
    if resolved_inc_ids != served_inc_ids:
        raise ValueError(f"{spec.run_id}: incident_log resolved IDs != missions served_incident_id set.")

    # 8. Five internal report counters: reconstruct & cross-check against GAMA XML
    reconstructed = reconstruct_report_counters(spec, ms, includes_dir=includes_dir)
    if xml_counters is not None:
        mismatches = {
            k: (xml_counters[k], reconstructed[k])
            for k in REPORT_COUNTER_NAMES
            if int(xml_counters[k]) != int(reconstructed[k])
        }
        if mismatches:
            raise ValueError(
                f"{spec.run_id}: MISMATCH between GAMA XML counters and CSV reconstruction: {mismatches}. "
                "Stop and investigate before running the batch."
            )
        final_counters = {k: int(xml_counters[k]) for k in REPORT_COUNTER_NAMES}
        counters_source = "gama_xml_verified"
    else:
        if not reconstructed["exact_after_window_known"]:
            raise ValueError(
                f"{spec.run_id}: GAMA XML counters unavailable and ambiguous after-window reports exist: "
                f"{reconstructed['ambiguous_after_window_ids']}."
            )
        final_counters = {k: int(reconstructed[k]) for k in REPORT_COUNTER_NAMES}
        counters_source = "csv_reconstructed"

    pending_unreached = int(
        ((ms["arrived_min"] == "") & ms["status"].isin(["open", "assigned", "unreachable"])).sum()
    )
    last_ts = ts.iloc[-1]
    avg_resp_val = last_ts["avg_response_min"]
    avg_resp_clean = "" if pd.isna(avg_resp_val) else float(avg_resp_val)

    return {
        "danger_person_minutes": float(last_ts["danger_person_minutes"]),
        "safe_pct": float(last_ts["safe_pct"]),
        "sheltered_pct": float(last_ts["sheltered_pct"]),
        "safe_at_home_pct": float(last_ts["safe_at_home_pct"]),
        "total_econ_damage_bvnd": float(last_ts["total_econ_damage_bvnd"]),
        "struct_damage_bvnd": float(last_ts["struct_damage_bvnd"]),
        "movable_damage_bvnd": float(last_ts["movable_damage_bvnd"]),
        "movable_saved_bvnd": float(last_ts["movable_saved_bvnd"]),
        "stranded_danger_people_end": int(last_ts["stranded_danger_people"]),
        "services_created": int(last_ts["services_created"]),
        "services_completed": int(last_ts["services_completed"]),
        "pending_unreached_missions": pending_unreached,
        "false_alarm_trips": int(last_ts["false_alarm_trips"]),
        "misclassified_handled": int(last_ts["misclassified_handled"]),
        "avg_response_min": avg_resp_clean,
        **final_counters,
        "reports_merged_into_non_crowd": int(reconstructed["reports_merged_into_non_crowd"]),
        "counters_source": counters_source,
    }


def load_manifest(manifest_path: Path = RUN_MANIFEST_PHASE4_PATH) -> pd.DataFrame:
    if not manifest_path.is_file():
        return pd.DataFrame(columns=PHASE4_MANIFEST_COLUMNS)
    df = pd.read_csv(manifest_path, keep_default_na=False)
    for col in PHASE4_MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[PHASE4_MANIFEST_COLUMNS]


def save_manifest_atomic(df: pd.DataFrame, manifest_path: Path = RUN_MANIFEST_PHASE4_PATH) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep canonical matrix order for known run_ids, followed by any extra run_ids.
    order_map = {s.run_id: idx for idx, s in enumerate(build_phase4_matrix())}
    out = df.copy()
    out["_sort_key"] = out["run_id"].map(lambda rid: order_map.get(str(rid), 10**6))
    out = out.sort_values(["_sort_key", "run_id"], kind="mergesort").drop(columns=["_sort_key"])
    out = out[PHASE4_MANIFEST_COLUMNS]
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + f".tmp.{os.getpid()}")
    out.to_csv(tmp_path, index=False, lineterminator="\n")
    os.replace(tmp_path, manifest_path)


def upsert_manifest_row(row: dict[str, Any], manifest_path: Path = RUN_MANIFEST_PHASE4_PATH) -> None:
    with _MANIFEST_LOCK:
        df = load_manifest(manifest_path)
        new_row = {col: row.get(col, "") for col in PHASE4_MANIFEST_COLUMNS}
        if not df.empty and (df["run_id"] == new_row["run_id"]).any():
            df = df[df["run_id"] != new_row["run_id"]].copy()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        save_manifest_atomic(df, manifest_path)


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def can_resume_run(
    spec: RunSpec,
    manifest_df: pd.DataFrame,
    current_model_hash: str,
    current_inputs_hash: str,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    includes_dir: Path = GAMA_INCLUDES_DIR,
) -> tuple[bool, str]:
    """Strict resume check: manifest status, model hash, inputs hash, full config, and live CSV validation."""
    if manifest_df.empty or not (manifest_df["run_id"] == spec.run_id).any():
        return False, "not_in_manifest"

    rec = manifest_df.loc[manifest_df["run_id"] == spec.run_id].iloc[-1]
    if str(rec["status"]).strip() != "completed":
        return False, f"status={rec['status']}"
    if str(rec["model_sha256_lf"]).strip() != current_model_hash:
        return False, "model_sha256_mismatch"
    if str(rec["inputs_sha256"]).strip() != current_inputs_hash:
        return False, "inputs_sha256_mismatch"

    # Full config equality checks
    try:
        checks = [
            (str(rec["experiment_group"]) == spec.experiment_group, "experiment_group"),
            (str(rec["sim_mode"]) == spec.sim_mode, "sim_mode"),
            (str(rec["flood_scenario"]) == spec.flood_scenario, "flood_scenario"),
            (int(rec["sim_seed"]) == spec.sim_seed, "sim_seed"),
            (math.isclose(float(rec["water_level_offset_m"]), spec.water_level_offset_m, abs_tol=1e-6), "water_level_offset_m"),
            (str(rec["delay_profile"]) == spec.delay_profile, "delay_profile"),
            (str(rec["scenario_dir"]) == spec.scenario_dir, "scenario_dir"),
            (int(rec["nb_households"]) == spec.nb_households, "nb_households"),
            (int(rec["nb_officials"]) == spec.nb_officials, "nb_officials"),
            (int(rec["nb_official_boats"]) == spec.nb_official_boats, "nb_official_boats"),
            (int(rec["nb_contributors"]) == spec.nb_contributors, "nb_contributors"),
            (math.isclose(float(rec["p_accept_service"]), spec.p_accept_service, abs_tol=1e-6), "p_accept_service"),
            (_as_bool(rec["enable_crowd_channel"]) == spec.enable_crowd_channel, "enable_crowd_channel"),
            (_as_bool(rec["light_display_mode"]) == spec.light_display_mode, "light_display_mode"),
            (math.isclose(float(rec["content_prep_rate_per_min"]), spec.content_prep_rate_per_min, abs_tol=1e-9), "content_prep_rate_per_min"),
            (_as_bool(rec["enable_local_packing"]) == spec.enable_local_packing, "enable_local_packing"),
            (int(rec["local_pack_max_hh_size"]) == spec.local_pack_max_hh_size, "local_pack_max_hh_size"),
            (str(rec["output_dir"]) == spec.output_dir_manifest_rel(logs_root), "output_dir"),
        ]
    except (ValueError, TypeError) as exc:
        return False, f"manifest_parse_error:{exc}"

    for ok, field in checks:
        if not ok:
            return False, f"config_mismatch:{field}"

    # Live re-validation of all 5 CSV outputs + reconciliation with manifest metrics & counters
    out_dir = spec.output_dir_path(logs_root)
    try:
        validated = validate_run_outputs(spec, out_dir, includes_dir=includes_dir, xml_counters=None)
    except Exception as exc:
        return False, f"output_validation_failed:{exc}"

    if not math.isclose(float(rec["danger_person_minutes"]), validated["danger_person_minutes"], abs_tol=1e-3):
        return False, "manifest_dpm_mismatch"
    if not math.isclose(float(rec["total_econ_damage_bvnd"]), validated["total_econ_damage_bvnd"], abs_tol=1e-5):
        return False, "manifest_econ_mismatch"
    for cname in (*REPORT_COUNTER_NAMES, "reports_merged_into_non_crowd"):
        if int(rec[cname]) != int(validated[cname]):
            return False, f"manifest_counter_mismatch:{cname}"

    for key in (
        "safe_pct", "sheltered_pct", "safe_at_home_pct", "struct_damage_bvnd",
        "movable_damage_bvnd", "movable_saved_bvnd", "stranded_danger_people_end",
        "services_created", "services_completed", "pending_unreached_missions",
        "false_alarm_trips", "misclassified_handled", "avg_response_min",
    ):
        if rec[key] == "" and validated[key] == "":
            continue
        if rec[key] == "" or validated[key] == "" or not math.isclose(
            float(rec[key]), float(validated[key]), rel_tol=0, abs_tol=1e-6
        ):
            return False, f"manifest_metric_mismatch:{key}"

    return True, "valid_cached"


def build_manifest_row(
    spec: RunSpec,
    validated: dict[str, Any],
    wall_elapsed_s: float,
    model_hash: str,
    inputs_hash: str,
    memory: str,
    workers: int,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    includes_dir: Path = GAMA_INCLUDES_DIR,
    model_path: Path = ENTRY_POINT,
) -> dict[str, Any]:
    try:
        model_rel = model_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        model_rel = model_path.resolve().as_posix()

    return {
        "run_id": spec.run_id,
        "phase": "phase4_batch",
        "sim_mode": spec.sim_mode,
        "flood_scenario": spec.flood_scenario,
        "sim_seed": spec.sim_seed,
        "water_level_offset_m": spec.water_level_offset_m,
        "delay_profile": spec.delay_profile,
        "scenario_dir": spec.scenario_dir,
        "nb_households": spec.nb_households,
        "nb_officials": spec.nb_officials,
        "nb_official_boats": spec.nb_official_boats,
        "nb_contributors": spec.nb_contributors,
        "p_accept_service": spec.p_accept_service,
        "enable_crowd_channel": spec.enable_crowd_channel,
        "light_display_mode": spec.light_display_mode,
        "price_base_year": ECONOMIC_PRICE_BASE_YEAR,
        "struct_max_vnd_m2": int(round(JRC_STRUCT_MAX_VND_PER_M2)),
        "content_max_vnd_m2": int(round(JRC_CONTENT_MAX_VND_PER_M2)),
        "volunteer_prep_bonus_per_min": VOLUNTEER_PREP_RATE_BONUS_PER_MIN,
        "gama_version": GAMA_VERSION,
        "model_path": model_rel,
        "inputs_dir": spec.inputs_dir_manifest_rel(includes_dir),
        "output_dir": spec.output_dir_manifest_rel(logs_root),
        "wall_elapsed_s": round(float(wall_elapsed_s), 3),
        "danger_person_minutes": validated["danger_person_minutes"],
        "safe_pct": validated["safe_pct"],
        "sheltered_pct": validated["sheltered_pct"],
        "safe_at_home_pct": validated["safe_at_home_pct"],
        "total_econ_damage_bvnd": validated["total_econ_damage_bvnd"],
        "struct_damage_bvnd": validated["struct_damage_bvnd"],
        "movable_damage_bvnd": validated["movable_damage_bvnd"],
        "movable_saved_bvnd": validated["movable_saved_bvnd"],
        "model_sha256_lf": model_hash,
        "content_prep_rate_per_min": spec.content_prep_rate_per_min,
        "enable_local_packing": spec.enable_local_packing,
        "local_pack_max_hh_size": spec.local_pack_max_hh_size,
        "experiment_group": spec.experiment_group,
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs_sha256": inputs_hash,
        "gama_heap_mem": memory,
        "workers_used": int(workers),
        "reports_emitted_obs": validated["reports_emitted_obs"],
        "reports_suppressed_obs": validated["reports_suppressed_obs"],
        "reports_received": validated["reports_received"],
        "reports_after_window": validated["reports_after_window"],
        "reports_dedup_merged": validated["reports_dedup_merged"],
        "reports_merged_into_non_crowd": validated["reports_merged_into_non_crowd"],
        "counters_source": validated["counters_source"],
        "stranded_danger_people_end": validated["stranded_danger_people_end"],
        "services_created": validated["services_created"],
        "services_completed": validated["services_completed"],
        "pending_unreached_missions": validated["pending_unreached_missions"],
        "false_alarm_trips": validated["false_alarm_trips"],
        "misclassified_handled": validated["misclassified_handled"],
        "avg_response_min": validated["avg_response_min"],
    }


def execute_single_run(
    spec: RunSpec,
    *,
    memory: str = "4096m",
    workers: int = 1,
    timeout_sec: int = 1800,
    keep_temp: bool = False,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    includes_dir: Path = GAMA_INCLUDES_DIR,
    ws_root: Path = GAMA_WS_DIR,
    model_path: Path = ENTRY_POINT,
    gama_headless_bat: Path = GAMA_HEADLESS_BAT,
    gama_headless_dir: Path = GAMA_HEADLESS_DIR,
    logger: logging.Logger | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one GAMA Headless simulation, parse XML counters, and validate all 5 CSV outputs."""
    if not gama_headless_bat.is_file():
        raise FileNotFoundError(f"GAMA headless launcher not found: {gama_headless_bat}")

    model_hash = model_sha256_lf(model_path)
    inputs_hash = compute_inputs_sha256(spec.flood_scenario, spec.scenario_dir, includes_dir=includes_dir)

    out_dir = spec.output_dir_path(logs_root)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_tmp = ws_root / f"phase4_{spec.run_id}_{os.getpid()}_{threading.get_ident()}"
    ws_dir = run_tmp / "ws"
    headless_out_dir = run_tmp / "headless_out"
    xml_path = run_tmp / f"plan_{spec.run_id}.xml"
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    ws_dir.mkdir(parents=True, exist_ok=True)
    headless_out_dir.mkdir(parents=True, exist_ok=True)

    xml_text = build_headless_xml(
        spec,
        output_dir_gama=spec.output_dir_for_gama(logs_root),
        model_path=model_path,
    )
    xml_path.write_text(xml_text, encoding="utf-8")

    cmd = [
        "cmd.exe",
        "/c",
        str(gama_headless_bat),
        "-m",
        memory,
        "-ws",
        str(ws_dir.resolve()),
        str(xml_path.resolve()),
        str(headless_out_dir.resolve()),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(gama_headless_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    subprocess_elapsed_s = time.perf_counter() - t0

    (headless_out_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (headless_out_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")

    stderr_text = proc.stderr or ""
    if proc.returncode != 0 or "The simulation has stopped before the end due to the following exception" in stderr_text:
        raise RuntimeError(
            f"{spec.run_id}: GAMA Headless failed (exit={proc.returncode}, elapsed={subprocess_elapsed_s:.1f}s). "
            f"Inspect {headless_out_dir}"
        )

    xml_info = parse_headless_xml_outputs(headless_out_dir)
    if not xml_info["xml_found"] or xml_info["monitors"].get("cycle_done") != SIM_TOTAL_STEPS:
        raise RuntimeError(
            f"{spec.run_id}: GAMA did not reach cycle_done={SIM_TOTAL_STEPS} "
            f"(xml_found={xml_info['xml_found']}, cycle_done={xml_info['monitors'].get('cycle_done')}). "
            f"Inspect {headless_out_dir}"
        )

    xml_counters = xml_info["report_counters"]
    if logger is not None and xml_counters is not None:
        logger.info("  XML report counters read directly from GAMA: %s", xml_counters)

    validated = validate_run_outputs(
        spec,
        out_dir,
        includes_dir=includes_dir,
        xml_counters=xml_counters,
    )

    xml_dpm = xml_info["monitors"].get("danger_person_minutes")
    if xml_dpm is not None and not math.isclose(xml_dpm, validated["danger_person_minutes"], abs_tol=1e-2):
        raise ValueError(
            f"{spec.run_id}: XML danger_person_minutes ({xml_dpm}) != CSV ({validated['danger_person_minutes']})."
        )
    xml_econ = xml_info["monitors"].get("total_econ_damage_bvnd")
    if xml_econ is not None and not math.isclose(xml_econ, validated["total_econ_damage_bvnd"], abs_tol=1e-4):
        raise ValueError(
            f"{spec.run_id}: XML total_econ_damage_bvnd ({xml_econ}) != CSV ({validated['total_econ_damage_bvnd']})."
        )

    gama_wall = xml_info["monitors"].get("wall_elapsed_s")
    recorded_wall_s = float(gama_wall) if (gama_wall is not None and gama_wall > 0) else subprocess_elapsed_s

    manifest_row = build_manifest_row(
        spec=spec,
        validated=validated,
        wall_elapsed_s=recorded_wall_s,
        model_hash=model_hash,
        inputs_hash=inputs_hash,
        memory=memory,
        workers=workers,
        logs_root=logs_root,
        includes_dir=includes_dir,
        model_path=model_path,
    )

    if not keep_temp:
        shutil.rmtree(run_tmp, ignore_errors=True)

    diagnostics = {
        "subprocess_elapsed_s": subprocess_elapsed_s,
        "gama_wall_elapsed_s": gama_wall,
        "xml_info": xml_info,
    }
    return manifest_row, diagnostics


def verify_trial_against_phase3(
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    phase3_logs_root: Path = SIM_LOGS_DIR,
) -> dict[str, dict[str, Any]]:
    """Compare all 10 CSVs of the Phase 4 trial pair against Phase 3 reference logs (LF-normalized)."""
    report: dict[str, dict[str, Any]] = {}
    for mode in PHASE3_TRIAL_MODES:
        p3_id = f"{PHASE3_TRIAL_SCENARIO}_{mode}"
        p4_id = phase4_run_id("oct2025", 42, mode)
        p3_dir = phase3_logs_root / p3_id
        p4_dir = logs_root / p4_id
        mode_res: dict[str, Any] = {
            "phase3_id": p3_id,
            "phase4_id": p4_id,
            "files": {},
            "all_lf_equal": True,
            "all_raw_byte_equal": True,
        }
        for fname in SIM_LOG_FILENAMES:
            f3 = p3_dir / fname
            f4 = p4_dir / fname
            if not f3.is_file():
                raise FileNotFoundError(f"Missing Phase 3 reference log: {f3}")
            if not f4.is_file():
                raise FileNotFoundError(f"Missing Phase 4 trial log: {f4}")
            b3 = f3.read_bytes()
            b4 = f4.read_bytes()
            n3 = b3.replace(b"\r\n", b"\n")
            n4 = b4.replace(b"\r\n", b"\n")
            raw_eq = b3 == b4
            lf_eq = n3 == n4
            if not raw_eq:
                mode_res["all_raw_byte_equal"] = False
            if not lf_eq:
                mode_res["all_lf_equal"] = False
            mode_res["files"][fname] = {
                "raw_byte_equal": raw_eq,
                "lf_equal": lf_eq,
                "phase3_bytes": len(b3),
                "phase4_bytes": len(b4),
                "phase3_lf_sha256": hashlib.sha256(n3).hexdigest(),
                "phase4_lf_sha256": hashlib.sha256(n4).hexdigest(),
            }
        report[mode] = mode_res

    failed = [
        f"{mode}/{fname}"
        for mode, info in report.items()
        for fname, finfo in info["files"].items()
        if not finfo["lf_equal"]
    ]
    if failed:
        raise AssertionError(f"Phase 4 trial pair differs from Phase 3 reference CSVs: {failed}")
    return report


def _assert_paired_invariants(
    run_id_a: str,
    run_id_b: str,
    logs_root: Path,
    label: str,
) -> None:
    ts_a = pd.read_csv(logs_root / run_id_a / "timeseries.csv")
    ts_b = pd.read_csv(logs_root / run_id_b / "timeseries.csv")
    t0_cols = (
        "water_level_m",
        "flooded_bld_pct",
        "awareness_pct",
        "sheltered_pct",
        "safe_at_home_pct",
        "pending_pct",
        "stranded_danger_people",
        "struct_damage_bvnd",
        "movable_damage_bvnd",
    )
    for col in t0_cols:
        if not math.isclose(float(ts_a[col].iloc[0]), float(ts_b[col].iloc[0]), abs_tol=1e-6):
            raise AssertionError(
                f"Paired t=0 mismatch ({label}) on {col}: {run_id_a}={ts_a[col].iloc[0]} vs {run_id_b}={ts_b[col].iloc[0]}"
            )
    if not np.allclose(ts_a["struct_damage_bvnd"], ts_b["struct_damage_bvnd"], atol=1e-6):
        max_diff = float(np.max(np.abs(ts_a["struct_damage_bvnd"] - ts_b["struct_damage_bvnd"])))
        raise AssertionError(
            f"Paired struct_damage_bvnd mismatch ({label}) between {run_id_a} and {run_id_b}: max_diff={max_diff}"
        )


def verify_group_reconciliation(
    group: str,
    manifest_df: pd.DataFrame,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
) -> dict[str, Any]:
    """Verify paired baseline/structural invariants for a completed experiment group."""
    completed_ids = set(manifest_df.loc[manifest_df["status"] == "completed", "run_id"])
    pairs_checked: list[tuple[str, str, str]] = []

    if group == "trial":
        r_th1 = phase4_run_id("oct2025", 42, "case1_official_only")
        r_th2 = phase4_run_id("oct2025", 42, "with_cs_ml")
        pairs_checked.append((r_th1, r_th2, "trial_oct2025_s42"))
    elif group == "main_core":
        for flood in FLOOD_SCENARIOS:
            for seed in SIM_SEEDS:
                r1 = phase4_run_id(flood, seed, "case1_official_only")
                r2 = phase4_run_id(flood, seed, "with_cs_ml")
                pairs_checked.append((r1, r2, f"main_{flood}_s{seed}"))
    elif group == "oracle_ref":
        for flood in FLOOD_SCENARIOS:
            for seed in SIM_SEEDS:
                r1 = phase4_run_id(flood, seed, "case1_official_only")
                ro = phase4_run_id(flood, seed, "with_cs_oracle")
                pairs_checked.append((r1, ro, f"oracle_{flood}_s{seed}"))
    elif group == "sens_offset":
        for offset_m in WATER_LEVEL_OFFSETS_M:
            for seed in SENSITIVITY_OFFSET_SEEDS:
                r1 = phase4_run_id(SENSITIVITY_FLOOD, seed, "case1_official_only", offset_m=offset_m)
                r2 = phase4_run_id(SENSITIVITY_FLOOD, seed, "with_cs_ml", offset_m=offset_m)
                pairs_checked.append((r1, r2, f"offset_{offset_m:+.2f}_s{seed}"))
    elif group == "sens_delay":
        for delay_profile in SENSITIVITY_DELAY_PROFILES:
            for seed in SENSITIVITY_DELAY_SEEDS:
                r1 = phase4_run_id(SENSITIVITY_FLOOD, seed, "case1_official_only", delay_profile="base")
                r2 = phase4_run_id(SENSITIVITY_FLOOD, seed, "with_cs_ml", delay_profile=delay_profile)
                pairs_checked.append((r1, r2, f"delay_{delay_profile}_s{seed}"))
    elif group == "sens_contributors":
        for nb_c in SENSITIVITY_CONTRIBUTORS_VALUES:
            for seed in SENSITIVITY_CONTRIBUTORS_SEEDS:
                r1 = phase4_run_id(SENSITIVITY_FLOOD, seed, "case1_official_only", nb_contributors=nb_c)
                r2 = phase4_run_id(SENSITIVITY_FLOOD, seed, "with_cs_ml", nb_contributors=nb_c)
                pairs_checked.append((r1, r2, f"contrib_{nb_c}_s{seed}"))
    elif group == "sens_p_accept":
        for p_acc in SENSITIVITY_P_ACCEPT_VALUES:
            for seed in SENSITIVITY_P_ACCEPT_SEEDS:
                r1 = phase4_run_id(SENSITIVITY_FLOOD, seed, "case1_official_only", p_accept_service=p_acc)
                r2 = phase4_run_id(SENSITIVITY_FLOOD, seed, "with_cs_ml", p_accept_service=p_acc)
                pairs_checked.append((r1, r2, f"p_accept_{p_acc:.2f}_s{seed}"))
    else:
        raise ValueError(f"Unsupported reconciliation group: {group}")

    missing_ids = sorted({rid for pair in pairs_checked for rid in pair[:2] if rid not in completed_ids})
    if missing_ids:
        raise RuntimeError(f"Group '{group}' reconciliation missing completed run(s): {missing_ids}")

    for ra, rb, lbl in pairs_checked:
        _assert_paired_invariants(ra, rb, logs_root, lbl)

    return {"group": group, "pairs_checked": len(pairs_checked), "status": "ok"}


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase4_batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def run_batch(
    *,
    group: str = "trial",
    run_ids: list[str] | None = None,
    workers: int = 1,
    memory: str = "4096m",
    resume: bool = True,
    dry_run: bool = False,
    verify_only: bool = False,
    verify_phase3: bool = False,
    timeout_sec: int = 1800,
    keep_temp: bool = False,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    manifest_path: Path = RUN_MANIFEST_PHASE4_PATH,
    includes_dir: Path = GAMA_INCLUDES_DIR,
    ws_root: Path = GAMA_WS_DIR,
    log_path: Path = PHASE4_BATCH_LOG_PATH,
) -> dict[str, Any]:
    """Orchestrate Phase 4 GAMA Headless execution, strict resume, per-run validation, and group checks."""
    _guard_phase3_isolation(logs_root, manifest_path)
    if workers < 1:
        raise ValueError("workers must be >= 1")

    logger = _setup_logger(log_path)
    specs = select_specs(group, run_ids=run_ids)
    model_hash = model_sha256_lf(ENTRY_POINT)
    manifest_df = load_manifest(manifest_path)

    logger.info(
        "Phase 4 runner | group=%s | selected=%d | workers=%d | memory=%s | resume=%s | model_sha256_lf=%s",
        group,
        len(specs),
        workers,
        memory,
        resume,
        model_hash,
    )

    to_run: list[RunSpec] = []
    skipped: list[str] = []
    skip_reasons: dict[str, str] = {}

    for spec in specs:
        in_hash = compute_inputs_sha256(spec.flood_scenario, spec.scenario_dir, includes_dir=includes_dir)
        if resume or verify_only:
            ok, reason = can_resume_run(
                spec,
                manifest_df,
                current_model_hash=model_hash,
                current_inputs_hash=in_hash,
                logs_root=logs_root,
                includes_dir=includes_dir,
            )
            if ok:
                skipped.append(spec.run_id)
                skip_reasons[spec.run_id] = reason
                continue
            skip_reasons[spec.run_id] = reason
        to_run.append(spec)

    if dry_run:
        logger.info("DRY RUN: %d reusable (skip), %d pending to execute.", len(skipped), len(to_run))
        for spec in specs:
            tag = "SKIP" if spec.run_id in skipped else "RUN "
            logger.info("  [%s] (%s) %s | reason=%s", tag, spec.experiment_group, spec.run_id, skip_reasons.get(spec.run_id, "forced"))
        return {"selected": len(specs), "skipped": len(skipped), "pending": len(to_run), "executed": 0}

    # A completed run can fail validation after a model, input or config change.
    # Preserve its logs. On a fresh checkout there are no local logs to protect.
    if resume and not verify_only:
        completed = set(manifest_df.loc[manifest_df["status"] == "completed", "run_id"])
        for spec in to_run:
            previous = spec.output_dir_path(logs_root)
            if spec.run_id in completed and previous.is_dir() and any(previous.iterdir()):
                raise FileExistsError(
                    f"Refusing to overwrite {previous} during --resume ({skip_reasons[spec.run_id]}). "
                    "Check the inputs and back up the previous run before retrying."
                )

    if verify_only:
        if to_run:
            details = {s.run_id: skip_reasons.get(s.run_id, "missing") for s in to_run}
            raise RuntimeError(f"Verify-only failed: {len(to_run)} run(s) incomplete or invalid: {details}")
        logger.info("All %d selected runs passed live validation.", len(specs))
    else:
        logger.info("Plan: %d skipped (validated cache), %d to execute.", len(skipped), len(to_run))
        executed_times: list[float] = []
        done_count = len(skipped)
        total_count = len(specs)
        completed_groups_checked: set[str] = set()

        def _maybe_check_groups(latest_manifest: pd.DataFrame) -> None:
            done_set = set(latest_manifest.loc[latest_manifest["status"] == "completed", "run_id"])
            groups_present = []
            if group == "trial":
                groups_present = ["trial"]
            else:
                groups_present = [g for g in GROUP_ORDER if any(s.experiment_group == g for s in specs)]
            for g in groups_present:
                if g in completed_groups_checked:
                    continue
                g_specs = select_specs(g)
                if all(s.run_id in done_set for s in g_specs):
                    # Also ensure baseline runs required by sensitivity/oracle groups exist before checking
                    try:
                        res = verify_group_reconciliation(g, latest_manifest, logs_root=logs_root)
                        logger.info(
                            "[GROUP OK] %s reconciled (%d paired comparisons verified).",
                            g,
                            res["pairs_checked"],
                        )
                        completed_groups_checked.add(g)
                    except RuntimeError as exc:
                        # Baseline group might not be part of this partial invocation; log warning and defer.
                        if "missing completed run" in str(exc) and group not in ("all", "baseline", "trial"):
                            logger.warning("[GROUP DEFERRED] %s: %s", g, exc)
                            completed_groups_checked.add(g)
                        else:
                            raise

        if workers == 1:
            for spec in to_run:
                logger.info(
                    "[%d/%d] Starting %s (group=%s, mode=%s, c=%d, p=%.2f)",
                    done_count + 1,
                    total_count,
                    spec.run_id,
                    spec.experiment_group,
                    spec.sim_mode,
                    spec.nb_contributors,
                    spec.p_accept_service,
                )
                row, diag = execute_single_run(
                    spec,
                    memory=memory,
                    workers=workers,
                    timeout_sec=timeout_sec,
                    keep_temp=keep_temp,
                    logs_root=logs_root,
                    includes_dir=includes_dir,
                    ws_root=ws_root,
                    logger=logger,
                )
                upsert_manifest_row(row, manifest_path=manifest_path)
                done_count += 1
                executed_times.append(diag["subprocess_elapsed_s"])
                remaining = total_count - done_count
                avg_s = sum(executed_times) / len(executed_times)
                eta_min = (remaining * avg_s) / 60.0
                logger.info(
                    "[%d/%d] DONE %s | wall=%.1fs (gama=%.1fs) | DPM=%.1f | econ=%.3fB | "
                    "counters(em=%d,sup=%d,rx=%d,aw=%d,dedup=%d,non_cr=%d,%s) | ETA=%.1f min",
                    done_count,
                    total_count,
                    spec.run_id,
                    diag["subprocess_elapsed_s"],
                    row["wall_elapsed_s"],
                    row["danger_person_minutes"],
                    row["total_econ_damage_bvnd"],
                    row["reports_emitted_obs"],
                    row["reports_suppressed_obs"],
                    row["reports_received"],
                    row["reports_after_window"],
                    row["reports_dedup_merged"],
                    row["reports_merged_into_non_crowd"],
                    row["counters_source"],
                    eta_min,
                )
                _maybe_check_groups(load_manifest(manifest_path))
        else:
            def _worker_task(idx_and_spec: tuple[int, RunSpec]) -> tuple[RunSpec, dict[str, Any], dict[str, Any]]:
                idx, sp = idx_and_spec
                if idx > 0 and idx < workers:
                    time.sleep(idx * 8.0)  # Stagger JVM startup to reduce OSGi configuration contention
                row, diag = execute_single_run(
                    sp,
                    memory=memory,
                    workers=workers,
                    timeout_sec=timeout_sec,
                    keep_temp=keep_temp,
                    logs_root=logs_root,
                    includes_dir=includes_dir,
                    ws_root=ws_root,
                    logger=logger,
                )
                return sp, row, diag

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_worker_task, (i, sp)) for i, sp in enumerate(to_run)]
                for fut in concurrent.futures.as_completed(futures):
                    sp, row, diag = fut.result()
                    upsert_manifest_row(row, manifest_path=manifest_path)
                    done_count += 1
                    executed_times.append(diag["subprocess_elapsed_s"])
                    remaining = total_count - done_count
                    avg_s = sum(executed_times) / len(executed_times)
                    eta_min = (remaining * avg_s / workers) / 60.0
                    logger.info(
                        "[%d/%d] DONE %s | wall=%.1fs | DPM=%.1f | counters(%s) | ETA=%.1f min",
                        done_count,
                        total_count,
                        sp.run_id,
                        diag["subprocess_elapsed_s"],
                        row["danger_person_minutes"],
                        row["counters_source"],
                        eta_min,
                    )
                    _maybe_check_groups(load_manifest(manifest_path))

    final_manifest = load_manifest(manifest_path)

    # Final group reconciliation for all selected groups (skip incomplete groups on single --run-id runs)
    reconciliation_summary: list[dict[str, Any]] = []
    if run_ids and not verify_only:
        groups_to_verify = []
    else:
        groups_to_verify = ["trial"] if group == "trial" else [
            g for g in GROUP_ORDER if any(s.experiment_group == g for s in specs)
        ]
    for g in groups_to_verify:
        try:
            res = verify_group_reconciliation(g, final_manifest, logs_root=logs_root)
            reconciliation_summary.append(res)
        except RuntimeError as exc:
            if "missing completed run" in str(exc) and group not in ("all", "baseline", "trial") and not verify_only:
                logger.warning("Skipping cross-group reconciliation for %s (baseline not yet run): %s", g, exc)
            else:
                raise

    phase3_cmp = None
    if verify_phase3 or group == "trial":
        phase3_cmp = verify_trial_against_phase3(logs_root=logs_root)
        logger.info("[PHASE 3 PARITY OK] All 10 CSV files match Phase 3 verification logs after LF normalization.")

    return {
        "selected": len(specs),
        "skipped": len(skipped),
        "executed": 0 if verify_only else len(to_run),
        "reconciliation": reconciliation_summary,
        "phase3_comparison": phase3_cmp,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and verify the Phase 4 GAMA Headless simulation matrix (118 runs).",
    )
    parser.add_argument(
        "--group",
        choices=CLI_GROUPS,
        default="trial",
        help="Experiment group to run (default: trial = oct2025 s42 TH1+TH2).",
    )
    parser.add_argument(
        "--run-id",
        dest="run_ids",
        nargs="+",
        default=None,
        help="Optional explicit run_id(s) to execute instead of full group.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent GAMA Headless workers (default: 1 sequential).",
    )
    parser.add_argument(
        "--memory",
        default="4096m",
        help="JVM max heap size passed to gama-headless.bat -m (default: 4096m).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse already validated runs matching model hash, input hash, and config (default: True).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned runs and resume/skip status without launching GAMA.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing logs, manifest, and paired group invariants without launching GAMA.",
    )
    parser.add_argument(
        "--verify-phase3",
        action="store_true",
        help="Compare the oct2025 s42 TH1-TH2 trial pair byte-for-byte against Phase 3 reference logs.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=1800,
        help="Per-run subprocess timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary XML/workspace directories inside .gama_ws/ after each run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_batch(
        group=args.group,
        run_ids=args.run_ids,
        workers=args.workers,
        memory=args.memory,
        resume=args.resume,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
        verify_phase3=args.verify_phase3,
        timeout_sec=args.timeout_sec,
        keep_temp=args.keep_temp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
