"""Phase 4 statistical analysis and publication-quality figure generation (sim_01..sim_08).

Reads the completed 118-run Phase 4 manifest (`results/run_manifest_phase4.csv`) and raw
simulation logs (`results/sim_logs_phase4/<run_id>/`), plus pre-GAMA audit tables
(`results/event_audit/scenarios_summary.csv`), to produce:

  1. Structured summary CSVs and JSON snapshot in `results/phase4/`:
     - runs_summary.csv
     - paired_baseline_diffs.csv
     - flood_aggregate_summary.csv
     - zone_aggregate_summary.csv
     - ml_error_and_pipeline_summary.csv
     - sensitivity_contributors_summary.csv
     - sensitivity_p_accept_summary.csv
     - sensitivity_offset_summary.csv
     - sensitivity_delay_summary.csv
     - phase4_key_findings.json

  2. Eight 300 DPI figures in `results/figures/`:
     - sim_01_human_safety_oct2025.png
     - sim_02_human_safety_nov2023.png
     - sim_03_awareness_and_critical_stakes.png
     - sim_04_economic_damage_jrc.png
     - sim_05_movable_assets_saved_by_zone.png
     - sim_06_field_response_and_ml_errors.png
     - sim_07_sensitivity_contributors_and_p_accept.png
     - sim_08_sensitivity_datum_offset.png

Usage (from flood_crowdsourcing_sim/):
  python -m src.analyze_simulation
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names
import numpy as np
import pandas as pd

from src.config import (
    ECONOMIC_PRICE_BASE_YEAR,
    EVENT_AUDIT_DIR,
    FIGURES_DIR,
    FLOOD_SCENARIOS,
    JRC_CONTENT_MAX_VND_PER_M2,
    JRC_STRUCT_MAX_VND_PER_M2,
    NB_CONTRIBUTORS,
    NB_HOUSEHOLDS,
    NB_SIMULATED_PEOPLE,
    OFFICIAL_BULLETINS_PATHS,
    P_ACCEPT_SERVICE,
    PARKER_MOVABLE_SHARE,
    PHASE4_RESULTS_DIR,
    PROJECT_ROOT,
    RUN_MANIFEST_PHASE4_PATH,
    SENSITIVITY_CONTRIBUTORS_SEEDS,
    SENSITIVITY_CONTRIBUTORS_VALUES,
    SENSITIVITY_DELAY_PROFILES,
    SENSITIVITY_DELAY_SEEDS,
    SENSITIVITY_FLOOD,
    SENSITIVITY_OFFSET_SEEDS,
    SENSITIVITY_P_ACCEPT_SEEDS,
    SENSITIVITY_P_ACCEPT_VALUES,
    SIM_FIGURE_PATHS,
    SIM_LOGS_PHASE4_DIR,
    SIM_MODES,
    SIM_SEEDS,
    SIM_START_HOUR_VN,
    SUBZONES,
    WATER_LEVEL_OFFSETS_M,
    ensure_directories,
    phase4_run_id,
)

MODE_LABELS_VI: dict[str, str] = {
    "case1_official_only": "TH1 · Chính thức",
    "with_cs_ml": "TH2 · Cộng đồng + ML",
    "with_cs_oracle": "Oracle (đối chứng phụ)",
}

MODE_COLORS: dict[str, str] = {
    "case1_official_only": "#334155",  # slate-700
    "with_cs_ml": "#2563eb",           # blue-600
    "with_cs_oracle": "#0f766e",       # teal-700
}

FLOOD_LABELS_VI: dict[str, str] = {
    "oct2025": "Lũ 27/10/2025 (lên nhanh từ 2,91→5,05 m)",
    "nov2023": "Lũ 15/11/2023 (đã ngập đầu kỳ 3,87→4,34→4,22 m)",
}

FLOOD_SHORT_VI: dict[str, str] = {
    "oct2025": "27/10/2025",
    "nov2023": "15/11/2023",
}

SUBZONE_LABELS_VI: dict[str, str] = {
    "con_hen": "Cồn Hến",
    "dong_ba_gia_hoi": "Đông Ba – Gia Hội",
    "phu_hoi_vy_da": "Phú Hội – Vỹ Dạ",
    "citadel_high": "Kinh thành",
}

DELAY_LABELS_VI: dict[str, str] = {
    "fast": "Nhanh\n(3–20 phút)",
    "base": "Cơ sở\n(6–45 phút)",
    "slow": "Chậm\n(15–90 phút)",
}


def _setup_mpl_style() -> None:
    font = "Segoe UI" if "Segoe UI" in get_font_names() else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.2,
        }
    )


def _safe_pct(num: float, den: float) -> float:
    return (100.0 * num / den) if abs(den) > 1e-12 else float("nan")


def _sample_std(vals: pd.Series | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def _resolve_run_dir(row: pd.Series | Any, logs_root: Path = SIM_LOGS_PHASE4_DIR) -> Path:
    out_dir = Path(str(row.output_dir))
    if not out_dir.is_absolute():
        candidate = PROJECT_ROOT / out_dir
        if candidate.is_dir():
            return candidate
    return logs_root / str(row.run_id)


def _load_audit_summary(audit_dir: Path = EVENT_AUDIT_DIR) -> pd.DataFrame:
    return pd.read_csv(audit_dir / "scenarios_summary.csv")


def load_enriched_runs(
    manifest_path: Path = RUN_MANIFEST_PHASE4_PATH,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    audit_dir: Path = EVENT_AUDIT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all completed Phase 4 runs and compute per-run + per-zone enriched summaries."""
    mf = pd.read_csv(manifest_path)
    mf = mf[mf["status"] == "completed"].copy().reset_index(drop=True)
    if len(mf) != 118:
        raise ValueError(f"Expected 118 completed runs in {manifest_path}, got {len(mf)}.")

    audit_df = _load_audit_summary(audit_dir).set_index("scenario")
    enriched_rows: list[dict[str, Any]] = []
    zone_frames: list[pd.DataFrame] = []

    for r in mf.itertuples():
        rdir = _resolve_run_dir(r, logs_root=logs_root)
        ts = pd.read_csv(rdir / "timeseries.csv")
        ms = pd.read_csv(rdir / "missions.csv", keep_default_na=False)
        zs = pd.read_csv(rdir / "zone_summary.csv")
        inc = pd.read_csv(rdir / "incident_log.csv")
        hh = pd.read_csv(rdir / "household_log.csv")

        last_ts = ts.iloc[-1]
        arrived_ms = ms[ms["arrived_min"] != ""]
        pending_unreached = int(
            ((ms["arrived_min"] == "") & ms["status"].isin(["open", "assigned", "unreachable"])).sum()
        )
        cancelled_ms = int((ms["status"] == "cancelled").sum())
        reassigned_ms = int((ms["status"] == "reassigned").sum())
        stale_ms = int((ms["status"] == "stale").sum())
        verify_empty = int((ms["site_action"] == "verify_empty").sum())
        serve_comp = int(((ms["site_action"] == "serve") & (ms["status"] == "completed")).sum())
        switch_comp = int(((ms["site_action"] == "switch") & (ms["status"] == "completed")).sum())

        off_assigned = int((ms["assigned_team_type"] == "official").sum())
        con_assigned = int((ms["assigned_team_type"] == "contributor").sum())
        off_completed = int(((ms["assigned_team_type"] == "official") & (ms["status"] == "completed")).sum())
        con_completed = int(((ms["assigned_team_type"] == "contributor") & (ms["status"] == "completed")).sum())

        crowd_missions = int(ms["source"].isin(["crowd_ml", "crowd_oracle"]).sum())
        patrol_missions = int((ms["source"] == "patrol_discovery").sum())
        field_missions = int((ms["source"] == "field_discovery").sum())
        bulletin_missions = int((ms["source"] == "official_bulletin").sum())

        # Incident stage totals (activated incidents only for detection/reach/completion rates)
        inc_act = inc[inc["activated_min"].notna()]
        hs_act = inc_act[inc_act["service_type"] == "help_shelter"]
        inc_act_n = len(inc_act)
        inc_det_n = int(inc_act["detected_min"].notna().sum())
        inc_rch_n = int(inc_act["reached_min"].notna().sum())
        inc_res_n = int(inc_act["resolved_min"].notna().sum())
        hs_act_n = len(hs_act)
        hs_det_n = int(hs_act["detected_min"].notna().sum())
        hs_rch_n = int(hs_act["reached_min"].notna().sum())
        hs_res_n = int(hs_act["resolved_min"].notna().sum())

        # Median response time & median help_shelter detection delay (from activated_min)
        if len(arrived_ms) > 0:
            resp_vals = arrived_ms["arrived_min"].astype(float) - arrived_ms["received_min"].astype(float)
            median_resp_min = float(resp_vals.median())
        else:
            median_resp_min = float("nan")
        hs_det_rows = hs_act[hs_act["detected_min"].notna()]
        hs_det_delay_mean = (
            float((hs_det_rows["detected_min"] - hs_det_rows["activated_min"]).mean())
            if len(hs_det_rows) > 0
            else float("nan")
        )

        # Vulnerable HH & critical road sums from zone_summary
        vuln_needed = int(zs["vulnerable_hh_needed"].sum())
        vuln_detected = int(zs["vulnerable_hh_detected"].sum())
        vuln_reached = int(zs["vulnerable_hh_reached"].sum())
        vuln_rescued = int(zs["vulnerable_hh_rescued"].sum())
        crit_cut = int(zs["critical_roads_cut"].sum())
        crit_detected = int(zs["critical_roads_detected"].sum())
        crit_reached = int(zs["critical_roads_reached"].sum())

        # Household final state counts (people & households)
        stranded_hh_end = int((hh["final_status"] == "stranded_danger").sum())
        sheltered_people_end = int(zs["sheltered_people"].sum())
        safe_at_home_people_end = int(zs["safe_at_home_people"].sum())
        pending_people_end = int(zs["pending_people"].sum())
        stranded_people_end = int(zs["stranded_danger_people"].sum())
        peak_stranded_people = int(ts["stranded_danger_people"].max())

        # Initial vs window damages
        init_struct = float(zs["initial_struct_damage_bvnd"].sum())
        init_mov = float(zs["initial_movable_damage_bvnd"].sum())
        win_struct = float(zs["window_struct_damage_bvnd"].sum())
        win_mov = float(zs["window_movable_damage_bvnd"].sum())

        # Pre-GAMA audit columns (scenario-level)
        aud = audit_df.loc[r.scenario_dir]

        row_dict = r._asdict()
        row_dict.pop("Index", None)
        row_dict.update(
            {
                "awareness_pct_end": float(last_ts["awareness_pct"]),
                "pending_pct_end": float(last_ts["pending_pct"]),
                "stranded_danger_pct_end": float(last_ts["stranded_danger_pct"]),
                "sheltered_people_end": sheltered_people_end,
                "safe_at_home_people_end": safe_at_home_people_end,
                "pending_people_end": pending_people_end,
                "stranded_danger_hh_end": stranded_hh_end,
                "peak_stranded_danger_people": peak_stranded_people,
                "initial_struct_damage_bvnd": init_struct,
                "initial_movable_damage_bvnd": init_mov,
                "window_struct_damage_bvnd": win_struct,
                "window_movable_damage_bvnd": win_mov,
                "missions_arrived": len(arrived_ms),
                "pending_unreached_missions": pending_unreached,
                "cancelled_missions": cancelled_ms,
                "reassigned_missions": reassigned_ms,
                "stale_missions": stale_ms,
                "serve_completed": serve_comp,
                "switch_completed": switch_comp,
                "verify_empty_trips": verify_empty,
                "median_response_min": median_resp_min,
                "official_assigned": off_assigned,
                "contributor_assigned": con_assigned,
                "official_completed": off_completed,
                "contributor_completed": con_completed,
                "crowd_missions": crowd_missions,
                "patrol_missions": patrol_missions,
                "field_missions": field_missions,
                "bulletin_missions": bulletin_missions,
                "incidents_activated": inc_act_n,
                "incidents_detected": inc_det_n,
                "incidents_reached": inc_rch_n,
                "incidents_resolved": inc_res_n,
                "hs_activated": hs_act_n,
                "hs_detected": hs_det_n,
                "hs_reached": hs_rch_n,
                "hs_resolved": hs_res_n,
                "hs_detection_delay_mean_min": hs_det_delay_mean,
                "vulnerable_hh_needed": vuln_needed,
                "vulnerable_hh_detected": vuln_detected,
                "vulnerable_hh_reached": vuln_reached,
                "vulnerable_hh_rescued": vuln_rescued,
                "vulnerable_rescued_pct_end": _safe_pct(vuln_rescued, vuln_needed),
                "critical_roads_cut": crit_cut,
                "critical_roads_detected": crit_detected,
                "critical_roads_reached": crit_reached,
                "audit_candidate_reports": int(aud["candidate_reports"]),
                "audit_ml_events": int(aud["ml_events"]),
                "audit_oracle_events": int(aud["oracle_events"]),
                "audit_ml_correct": int(aud["ml_correct"]),
                "audit_ml_misclassified": int(aud["ml_misclassified"]),
                "audit_ml_missed_fn": int(aud["ml_missed_fn"]),
                "audit_ml_false_alarm_fp": int(aud["ml_false_alarm_fp"]),
                "audit_ml_filtered_tn": int(aud["ml_filtered_tn"]),
                "audit_dedup_preview_merges": int(aud["online_dedup_preview_merges"]),
                "audit_after_window_ml": int(aud["after_window_ml"]),
            }
        )
        enriched_rows.append(row_dict)

        zs_copy = zs.copy()
        zs_copy.insert(0, "run_id", r.run_id)
        zs_copy.insert(1, "experiment_group", r.experiment_group)
        zs_copy.insert(2, "flood_scenario", r.flood_scenario)
        zs_copy.insert(3, "sim_seed", int(r.sim_seed))
        zs_copy.insert(4, "sim_mode", r.sim_mode)
        zone_frames.append(zs_copy)

    runs_df = pd.DataFrame(enriched_rows)
    zones_df = pd.concat(zone_frames, ignore_index=True)
    return runs_df, zones_df


def build_paired_baseline_diffs(
    runs_df: pd.DataFrame,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
) -> pd.DataFrame:
    """Compute exact paired differences for the 10 baseline pairs (2 floods x 5 seeds)."""
    by_id = runs_df.set_index("run_id")
    rows: list[dict[str, Any]] = []

    for flood in FLOOD_SCENARIOS:
        for seed in SIM_SEEDS:
            id1 = phase4_run_id(flood, seed, "case1_official_only")
            id2 = phase4_run_id(flood, seed, "with_cs_ml")
            ido = phase4_run_id(flood, seed, "with_cs_oracle")
            r1 = by_id.loc[id1]
            r2 = by_id.loc[id2]
            ro = by_id.loc[ido]

            # Verify exact tick-by-tick structural damage equality across all 301 ticks
            ts1 = pd.read_csv(_resolve_run_dir(r1, logs_root) / "timeseries.csv")
            ts2 = pd.read_csv(_resolve_run_dir(r2, logs_root) / "timeseries.csv")
            tso = pd.read_csv(_resolve_run_dir(ro, logs_root) / "timeseries.csv")
            struct_diff_ml = float(np.max(np.abs(ts1["struct_damage_bvnd"] - ts2["struct_damage_bvnd"])))
            struct_diff_or = float(np.max(np.abs(ts1["struct_damage_bvnd"] - tso["struct_damage_bvnd"])))

            dpm_red_ml = float(r1["danger_person_minutes"] - r2["danger_person_minutes"])
            dpm_red_or = float(r1["danger_person_minutes"] - ro["danger_person_minutes"])
            econ_red_ml = float(r1["total_econ_damage_bvnd"] - r2["total_econ_damage_bvnd"])
            econ_red_or = float(r1["total_econ_damage_bvnd"] - ro["total_econ_damage_bvnd"])
            mov_saved_gain_ml = float(r2["movable_saved_bvnd"] - r1["movable_saved_bvnd"])
            mov_saved_gain_or = float(ro["movable_saved_bvnd"] - r1["movable_saved_bvnd"])

            rows.append(
                {
                    "flood_scenario": flood,
                    "sim_seed": int(seed),
                    "is_phase3_tuning_seed": bool(seed == 42),
                    "dpm_th1": float(r1["danger_person_minutes"]),
                    "dpm_th2": float(r2["danger_person_minutes"]),
                    "dpm_oracle": float(ro["danger_person_minutes"]),
                    "dpm_reduction_ml": dpm_red_ml,
                    "dpm_reduction_ml_pct": _safe_pct(dpm_red_ml, float(r1["danger_person_minutes"])),
                    "dpm_reduction_oracle": dpm_red_or,
                    "dpm_reduction_oracle_pct": _safe_pct(dpm_red_or, float(r1["danger_person_minutes"])),
                    "ml_share_of_oracle_dpm_pct": _safe_pct(dpm_red_ml, dpm_red_or),
                    "stranded_end_th1": int(r1["stranded_danger_people_end"]),
                    "stranded_end_th2": int(r2["stranded_danger_people_end"]),
                    "stranded_end_oracle": int(ro["stranded_danger_people_end"]),
                    "stranded_end_reduction_ml": int(r1["stranded_danger_people_end"] - r2["stranded_danger_people_end"]),
                    "stranded_end_reduction_oracle": int(r1["stranded_danger_people_end"] - ro["stranded_danger_people_end"]),
                    "safe_pct_th1": float(r1["safe_pct"]),
                    "safe_pct_th2": float(r2["safe_pct"]),
                    "safe_pct_oracle": float(ro["safe_pct"]),
                    "safe_pp_gain_ml": float(r2["safe_pct"] - r1["safe_pct"]),
                    "safe_pp_gain_oracle": float(ro["safe_pct"] - r1["safe_pct"]),
                    "sheltered_pp_gain_ml": float(r2["sheltered_pct"] - r1["sheltered_pct"]),
                    "safe_at_home_pp_gain_ml": float(r2["safe_at_home_pct"] - r1["safe_at_home_pct"]),
                    "awareness_pp_gain_ml": float(r2["awareness_pct_end"] - r1["awareness_pct_end"]),
                    "struct_damage_bvnd_th1": float(r1["struct_damage_bvnd"]),
                    "struct_damage_bvnd_th2": float(r2["struct_damage_bvnd"]),
                    "struct_damage_bvnd_oracle": float(ro["struct_damage_bvnd"]),
                    "struct_max_abs_diff_ml_301ticks": struct_diff_ml,
                    "struct_max_abs_diff_oracle_301ticks": struct_diff_or,
                    "total_econ_bvnd_th1": float(r1["total_econ_damage_bvnd"]),
                    "total_econ_bvnd_th2": float(r2["total_econ_damage_bvnd"]),
                    "total_econ_bvnd_oracle": float(ro["total_econ_damage_bvnd"]),
                    "econ_reduction_ml_bvnd": econ_red_ml,
                    "econ_reduction_ml_pct": _safe_pct(econ_red_ml, float(r1["total_econ_damage_bvnd"])),
                    "econ_reduction_oracle_bvnd": econ_red_or,
                    "movable_saved_bvnd_th1": float(r1["movable_saved_bvnd"]),
                    "movable_saved_bvnd_th2": float(r2["movable_saved_bvnd"]),
                    "movable_saved_bvnd_oracle": float(ro["movable_saved_bvnd"]),
                    "movable_saved_gain_ml_bvnd": mov_saved_gain_ml,
                    "movable_saved_gain_oracle_bvnd": mov_saved_gain_or,
                    "avg_response_min_th1": float(r1["avg_response_min"]),
                    "avg_response_min_th2": float(r2["avg_response_min"]),
                    "avg_response_min_oracle": float(ro["avg_response_min"]),
                    "pending_unreached_th1": int(r1["pending_unreached_missions"]),
                    "pending_unreached_th2": int(r2["pending_unreached_missions"]),
                    "pending_unreached_oracle": int(ro["pending_unreached_missions"]),
                    "false_alarm_trips_th1": int(r1["false_alarm_trips"]),
                    "false_alarm_trips_th2": int(r2["false_alarm_trips"]),
                    "false_alarm_trips_oracle": int(ro["false_alarm_trips"]),
                    "hs_resolved_th1": int(r1["hs_resolved"]),
                    "hs_resolved_th2": int(r2["hs_resolved"]),
                    "hs_resolved_oracle": int(ro["hs_resolved"]),
                }
            )
    return pd.DataFrame(rows)


def build_flood_aggregate_summary(
    runs_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize baseline performance per (flood, mode) and paired differences (all 5 seeds & excluding seed 42)."""
    base = runs_df[runs_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    rows: list[dict[str, Any]] = []

    for flood in FLOOD_SCENARIOS:
        p_sub = paired_df[paired_df["flood_scenario"] == flood]
        p_ex42 = p_sub[~p_sub["is_phase3_tuning_seed"]]

        for mode in SIM_MODES:
            sub = base[(base["flood_scenario"] == flood) & (base["sim_mode"] == mode)]
            sub_ex42 = sub[sub["sim_seed"] != 42]
            vuln_need_sum = int(sub["vulnerable_hh_needed"].sum())
            vuln_resc_sum = int(sub["vulnerable_hh_rescued"].sum())
            crit_cut_sum = int(sub["critical_roads_cut"].sum())
            crit_rch_sum = int(sub["critical_roads_reached"].sum())

            row: dict[str, Any] = {
                "flood_scenario": flood,
                "sim_mode": mode,
                "n_seeds": len(sub),
                "dpm_mean": float(sub["danger_person_minutes"].mean()),
                "dpm_sd": _sample_std(sub["danger_person_minutes"]),
                "dpm_min": float(sub["danger_person_minutes"].min()),
                "dpm_max": float(sub["danger_person_minutes"].max()),
                "dpm_mean_ex_s42": float(sub_ex42["danger_person_minutes"].mean()),
                "stranded_end_mean": float(sub["stranded_danger_people_end"].mean()),
                "stranded_end_sd": _sample_std(sub["stranded_danger_people_end"]),
                "safe_pct_mean": float(sub["safe_pct"].mean()),
                "safe_pct_sd": _sample_std(sub["safe_pct"]),
                "sheltered_pct_mean": float(sub["sheltered_pct"].mean()),
                "safe_at_home_pct_mean": float(sub["safe_at_home_pct"].mean()),
                "awareness_pct_mean": float(sub["awareness_pct_end"].mean()),
                "total_econ_bvnd_mean": float(sub["total_econ_damage_bvnd"].mean()),
                "total_econ_bvnd_sd": _sample_std(sub["total_econ_damage_bvnd"]),
                "struct_damage_bvnd_mean": float(sub["struct_damage_bvnd"].mean()),
                "movable_damage_bvnd_mean": float(sub["movable_damage_bvnd"].mean()),
                "movable_saved_bvnd_mean": float(sub["movable_saved_bvnd"].mean()),
                "avg_response_min_mean": float(sub["avg_response_min"].mean()),
                "pending_unreached_mean": float(sub["pending_unreached_missions"].mean()),
                "services_created_mean": float(sub["services_created"].mean()),
                "services_completed_mean": float(sub["services_completed"].mean()),
                "false_alarm_trips_mean": float(sub["false_alarm_trips"].mean()),
                "vulnerable_rescued_pooled_pct": _safe_pct(vuln_resc_sum, vuln_need_sum),
                "vulnerable_rescued_pooled_ratio": f"{vuln_resc_sum}/{vuln_need_sum}",
                "critical_roads_reached_pooled_pct": _safe_pct(crit_rch_sum, crit_cut_sum),
                "critical_roads_reached_pooled_ratio": f"{crit_rch_sum}/{crit_cut_sum}",
            }

            if mode == "with_cs_ml":
                row.update(
                    {
                        "paired_dpm_reduction_mean": float(p_sub["dpm_reduction_ml"].mean()),
                        "paired_dpm_reduction_sd": _sample_std(p_sub["dpm_reduction_ml"]),
                        "paired_dpm_reduction_min": float(p_sub["dpm_reduction_ml"].min()),
                        "paired_dpm_reduction_max": float(p_sub["dpm_reduction_ml"].max()),
                        "paired_dpm_reduction_pct_mean": float(p_sub["dpm_reduction_ml_pct"].mean()),
                        "paired_dpm_reduction_pct_sd": _sample_std(p_sub["dpm_reduction_ml_pct"]),
                        "paired_dpm_reduction_mean_ex_s42": float(p_ex42["dpm_reduction_ml"].mean()),
                        "paired_dpm_reduction_pct_mean_ex_s42": float(p_ex42["dpm_reduction_ml_pct"].mean()),
                        "seeds_with_positive_dpm_gain": int((p_sub["dpm_reduction_ml"] > 0).sum()),
                        "paired_safe_pp_gain_mean": float(p_sub["safe_pp_gain_ml"].mean()),
                        "paired_econ_reduction_bvnd_mean": float(p_sub["econ_reduction_ml_bvnd"].mean()),
                    }
                )
            elif mode == "with_cs_oracle":
                row.update(
                    {
                        "paired_dpm_reduction_mean": float(p_sub["dpm_reduction_oracle"].mean()),
                        "paired_dpm_reduction_sd": _sample_std(p_sub["dpm_reduction_oracle"]),
                        "paired_dpm_reduction_min": float(p_sub["dpm_reduction_oracle"].min()),
                        "paired_dpm_reduction_max": float(p_sub["dpm_reduction_oracle"].max()),
                        "paired_dpm_reduction_pct_mean": float(p_sub["dpm_reduction_oracle_pct"].mean()),
                        "paired_dpm_reduction_pct_sd": _sample_std(p_sub["dpm_reduction_oracle_pct"]),
                        "paired_dpm_reduction_mean_ex_s42": float(p_ex42["dpm_reduction_oracle"].mean()),
                        "paired_dpm_reduction_pct_mean_ex_s42": float(p_ex42["dpm_reduction_oracle_pct"].mean()),
                        "seeds_with_positive_dpm_gain": int((p_sub["dpm_reduction_oracle"] > 0).sum()),
                        "paired_safe_pp_gain_mean": float(p_sub["safe_pp_gain_oracle"].mean()),
                        "paired_econ_reduction_bvnd_mean": float(p_sub["econ_reduction_oracle_bvnd"].mean()),
                    }
                )
            else:
                for k in (
                    "paired_dpm_reduction_mean",
                    "paired_dpm_reduction_sd",
                    "paired_dpm_reduction_min",
                    "paired_dpm_reduction_max",
                    "paired_dpm_reduction_pct_mean",
                    "paired_dpm_reduction_pct_sd",
                    "paired_dpm_reduction_mean_ex_s42",
                    "paired_dpm_reduction_pct_mean_ex_s42",
                    "seeds_with_positive_dpm_gain",
                    "paired_safe_pp_gain_mean",
                    "paired_econ_reduction_bvnd_mean",
                ):
                    row[k] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def build_zone_aggregate_summary(zones_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate zone-level metrics across the 5 baseline seeds per (flood, subzone, mode)."""
    base_z = zones_df[zones_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    rows: list[dict[str, Any]] = []
    for flood in FLOOD_SCENARIOS:
        for sz in SUBZONES:
            for mode in SIM_MODES:
                sub = base_z[
                    (base_z["flood_scenario"] == flood)
                    & (base_z["subzone"] == sz)
                    & (base_z["sim_mode"] == mode)
                ]
                pot_mov = sub["movable_damage_bvnd"] + sub["movable_saved_bvnd"]
                prot_ratio = 100.0 * sub["movable_saved_bvnd"] / pot_mov.replace(0, np.nan)
                rows.append(
                    {
                        "flood_scenario": flood,
                        "subzone": sz,
                        "subzone_vi": SUBZONE_LABELS_VI[sz],
                        "sim_mode": mode,
                        "n_seeds": len(sub),
                        "households_mean": float(sub["households"].mean()),
                        "people_mean": float(sub["people"].mean()),
                        "sheltered_people_mean": float(sub["sheltered_people"].mean()),
                        "safe_at_home_people_mean": float(sub["safe_at_home_people"].mean()),
                        "stranded_danger_people_mean": float(sub["stranded_danger_people"].mean()),
                        "danger_person_minutes_mean": float(sub["danger_person_minutes"].mean()),
                        "danger_person_minutes_sd": _sample_std(sub["danger_person_minutes"]),
                        "struct_damage_bvnd_mean": float(sub["struct_damage_bvnd"].mean()),
                        "movable_damage_bvnd_mean": float(sub["movable_damage_bvnd"].mean()),
                        "movable_saved_bvnd_mean": float(sub["movable_saved_bvnd"].mean()),
                        "movable_saved_bvnd_sd": _sample_std(sub["movable_saved_bvnd"]),
                        "initial_movable_damage_bvnd_mean": float(sub["initial_movable_damage_bvnd"].mean()),
                        "window_movable_damage_bvnd_mean": float(sub["window_movable_damage_bvnd"].mean()),
                        "movable_protected_pct_mean": float(prot_ratio.mean()),
                        "vulnerable_hh_needed_sum": int(sub["vulnerable_hh_needed"].sum()),
                        "vulnerable_hh_detected_sum": int(sub["vulnerable_hh_detected"].sum()),
                        "vulnerable_hh_reached_sum": int(sub["vulnerable_hh_reached"].sum()),
                        "vulnerable_hh_rescued_sum": int(sub["vulnerable_hh_rescued"].sum()),
                        "critical_roads_cut_sum": int(sub["critical_roads_cut"].sum()),
                        "critical_roads_detected_sum": int(sub["critical_roads_detected"].sum()),
                        "critical_roads_reached_sum": int(sub["critical_roads_reached"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def build_ml_pipeline_summary(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-flood mean pipeline summary separating pre-GAMA audit from in-GAMA execution."""
    base = runs_df[runs_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    cols = [
        "audit_candidate_reports",
        "audit_ml_events",
        "audit_oracle_events",
        "audit_ml_correct",
        "audit_ml_misclassified",
        "audit_ml_missed_fn",
        "audit_ml_false_alarm_fp",
        "audit_ml_filtered_tn",
        "audit_dedup_preview_merges",
        "reports_emitted_obs",
        "reports_suppressed_obs",
        "reports_received",
        "reports_after_window",
        "reports_dedup_merged",
        "reports_merged_into_non_crowd",
        "crowd_missions",
        "patrol_missions",
        "field_missions",
        "bulletin_missions",
        "services_created",
        "missions_arrived",
        "services_completed",
        "pending_unreached_missions",
        "cancelled_missions",
        "reassigned_missions",
        "stale_missions",
        "verify_empty_trips",
        "serve_completed",
        "switch_completed",
        "official_assigned",
        "contributor_assigned",
        "avg_response_min",
        "median_response_min",
    ]
    rows: list[dict[str, Any]] = []
    for flood in FLOOD_SCENARIOS:
        for mode in SIM_MODES:
            sub = base[(base["flood_scenario"] == flood) & (base["sim_mode"] == mode)]
            entry: dict[str, Any] = {"flood_scenario": flood, "sim_mode": mode, "n_seeds": len(sub)}
            for c in cols:
                entry[f"{c}_mean"] = float(sub[c].mean())
                entry[f"{c}_sd"] = _sample_std(sub[c])
            rows.append(entry)
    return pd.DataFrame(rows)


def _summarize_paired_sensitivity(
    runs_df: pd.DataFrame,
    axis_name: str,
    param_values: list[Any],
    seeds: list[int],
    lookup_pair_ids,
) -> pd.DataFrame:
    """Compute paired TH1 vs TH2 sensitivity table strictly using the exact same seed set at every level."""
    by_id = runs_df.set_index("run_id")
    rows: list[dict[str, Any]] = []

    for val in param_values:
        per_seed = []
        for seed in seeds:
            id1, id2 = lookup_pair_ids(val, seed)
            r1 = by_id.loc[id1]
            r2 = by_id.loc[id2]
            dpm_red = float(r1["danger_person_minutes"] - r2["danger_person_minutes"])
            per_seed.append(
                {
                    "seed": seed,
                    "dpm_th1": float(r1["danger_person_minutes"]),
                    "dpm_th2": float(r2["danger_person_minutes"]),
                    "dpm_red": dpm_red,
                    "dpm_red_pct": _safe_pct(dpm_red, float(r1["danger_person_minutes"])),
                    "safe_th1": float(r1["safe_pct"]),
                    "safe_th2": float(r2["safe_pct"]),
                    "safe_gain_pp": float(r2["safe_pct"] - r1["safe_pct"]),
                    "econ_th1": float(r1["total_econ_damage_bvnd"]),
                    "econ_th2": float(r2["total_econ_damage_bvnd"]),
                    "econ_red": float(r1["total_econ_damage_bvnd"] - r2["total_econ_damage_bvnd"]),
                    "resp_th1": float(r1["avg_response_min"]),
                    "resp_th2": float(r2["avg_response_min"]),
                    "pend_th1": int(r1["pending_unreached_missions"]),
                    "pend_th2": int(r2["pending_unreached_missions"]),
                    "fa_th1": int(r1["false_alarm_trips"]),
                    "fa_th2": int(r2["false_alarm_trips"]),
                }
            )
        pdf = pd.DataFrame(per_seed)
        rows.append(
            {
                "axis": axis_name,
                "param_value": val,
                "n_seeds": len(seeds),
                "seeds": ";".join(str(s) for s in seeds),
                "dpm_th1_mean": float(pdf["dpm_th1"].mean()),
                "dpm_th1_sd": _sample_std(pdf["dpm_th1"]),
                "dpm_th2_mean": float(pdf["dpm_th2"].mean()),
                "dpm_th2_sd": _sample_std(pdf["dpm_th2"]),
                "dpm_reduction_mean": float(pdf["dpm_red"].mean()),
                "dpm_reduction_sd": _sample_std(pdf["dpm_red"]),
                "dpm_reduction_min": float(pdf["dpm_red"].min()),
                "dpm_reduction_max": float(pdf["dpm_red"].max()),
                "dpm_reduction_pct_mean": float(pdf["dpm_red_pct"].mean()),
                "dpm_reduction_pct_sd": _sample_std(pdf["dpm_red_pct"]),
                "seeds_positive_gain": int((pdf["dpm_red"] > 0).sum()),
                "safe_pct_th1_mean": float(pdf["safe_th1"].mean()),
                "safe_pct_th2_mean": float(pdf["safe_th2"].mean()),
                "safe_pp_gain_mean": float(pdf["safe_gain_pp"].mean()),
                "total_econ_th1_bvnd_mean": float(pdf["econ_th1"].mean()),
                "total_econ_th2_bvnd_mean": float(pdf["econ_th2"].mean()),
                "econ_reduction_bvnd_mean": float(pdf["econ_red"].mean()),
                "avg_response_th1_mean": float(pdf["resp_th1"].mean()),
                "avg_response_th2_mean": float(pdf["resp_th2"].mean()),
                "pending_unreached_th1_mean": float(pdf["pend_th1"].mean()),
                "pending_unreached_th2_mean": float(pdf["pend_th2"].mean()),
                "false_alarm_th1_mean": float(pdf["fa_th1"].mean()),
                "false_alarm_th2_mean": float(pdf["fa_th2"].mean()),
                # Individual paired reductions serialized for plotting scatter points cleanly
                "per_seed_dpm_reduction": json.dumps({int(r.seed): float(r.dpm_red) for r in pdf.itertuples()}),
                "per_seed_dpm_reduction_pct": json.dumps({int(r.seed): round(float(r.dpm_red_pct), 4) for r in pdf.itertuples()}),
            }
        )
    return pd.DataFrame(rows)


def build_all_sensitivity_tables(runs_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sens_contrib = _summarize_paired_sensitivity(
        runs_df,
        axis_name="nb_contributors",
        param_values=list(SENSITIVITY_CONTRIBUTORS_VALUES),
        seeds=list(SENSITIVITY_CONTRIBUTORS_SEEDS),
        lookup_pair_ids=lambda c, s: (
            phase4_run_id(SENSITIVITY_FLOOD, s, "case1_official_only", nb_contributors=int(c)),
            phase4_run_id(SENSITIVITY_FLOOD, s, "with_cs_ml", nb_contributors=int(c)),
        ),
    )
    sens_p_accept = _summarize_paired_sensitivity(
        runs_df,
        axis_name="p_accept_service",
        param_values=list(SENSITIVITY_P_ACCEPT_VALUES),
        seeds=list(SENSITIVITY_P_ACCEPT_SEEDS),
        lookup_pair_ids=lambda p, s: (
            phase4_run_id(SENSITIVITY_FLOOD, s, "case1_official_only", p_accept_service=float(p)),
            phase4_run_id(SENSITIVITY_FLOOD, s, "with_cs_ml", p_accept_service=float(p)),
        ),
    )
    sens_offset = _summarize_paired_sensitivity(
        runs_df,
        axis_name="water_level_offset_m",
        param_values=list(WATER_LEVEL_OFFSETS_M),
        seeds=list(SENSITIVITY_OFFSET_SEEDS),
        lookup_pair_ids=lambda off, s: (
            phase4_run_id(SENSITIVITY_FLOOD, s, "case1_official_only", offset_m=float(off)),
            phase4_run_id(SENSITIVITY_FLOOD, s, "with_cs_ml", offset_m=float(off)),
        ),
    )
    sens_delay = _summarize_paired_sensitivity(
        runs_df,
        axis_name="delay_profile",
        param_values=list(SENSITIVITY_DELAY_PROFILES),
        seeds=list(SENSITIVITY_DELAY_SEEDS),
        lookup_pair_ids=lambda dp, s: (
            # TH1 has no crowd channel, so TH1 baseline is reused for fast/base/slow on the exact same 3 seeds
            phase4_run_id(SENSITIVITY_FLOOD, s, "case1_official_only", delay_profile="base"),
            phase4_run_id(SENSITIVITY_FLOOD, s, "with_cs_ml", delay_profile=str(dp)),
        ),
    )
    return {
        "contributors": sens_contrib,
        "p_accept": sens_p_accept,
        "offset": sens_offset,
        "delay": sens_delay,
    }


def _load_baseline_timeseries_bundle(
    runs_df: pd.DataFrame,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Load and aggregate 301-tick timeseries arrays across 5 seeds for each (flood, mode)."""
    by_id = runs_df.set_index("run_id")
    cols = (
        "minute",
        "water_level_m",
        "awareness_pct",
        "sheltered_pct",
        "safe_at_home_pct",
        "safe_pct",
        "pending_pct",
        "stranded_danger_people",
        "stranded_danger_pct",
        "danger_person_minutes",
        "struct_damage_bvnd",
        "movable_damage_bvnd",
        "movable_saved_bvnd",
        "total_econ_damage_bvnd",
    )
    bundle: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for flood in FLOOD_SCENARIOS:
        for mode in SIM_MODES:
            stacks: dict[str, list[np.ndarray]] = {c: [] for c in cols}
            for seed in SIM_SEEDS:
                rid = phase4_run_id(flood, seed, mode)
                ts = pd.read_csv(_resolve_run_dir(by_id.loc[rid], logs_root) / "timeseries.csv")
                for c in cols:
                    stacks[c].append(ts[c].to_numpy(dtype=float))
            out: dict[str, np.ndarray] = {"minute": stacks["minute"][0]}
            out["hours"] = SIM_START_HOUR_VN + out["minute"] / 60.0
            for c in cols[1:]:
                mat = np.vstack(stacks[c])
                out[f"{c}_mean"] = mat.mean(axis=0)
                out[f"{c}_sd"] = mat.std(axis=0, ddof=1)
                out[f"{c}_min"] = mat.min(axis=0)
                out[f"{c}_max"] = mat.max(axis=0)
            bundle[(flood, mode)] = out
    return bundle


# ------------------------------------------------------------------------------
# Figure generators (sim_01 .. sim_08 at 300 DPI)
# ------------------------------------------------------------------------------


def _plot_human_safety_flood(
    flood: str,
    ts_bundle: dict[tuple[str, str], dict[str, np.ndarray]],
    paired_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    t1 = ts_bundle[(flood, "case1_official_only")]
    t2 = ts_bundle[(flood, "with_cs_ml")]
    to = ts_bundle[(flood, "with_cs_oracle")]
    hours = t1["hours"]
    p_sub = paired_df[paired_df["flood_scenario"] == flood].sort_values("sim_seed")

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2), dpi=300, facecolor="white")
    xticks = [5, 8, 11, 14, 17, 20]
    xtick_labels = [f"{h:02d}h" for h in xticks]

    # Panel a: Four mutually exclusive states (% of 3,656 people), TH1 dashed vs TH2 solid + water level
    ax = axes[0, 0]
    state_specs = [
        ("safe_at_home_pct", "An toàn tại nhà", "#10b981"),
        ("sheltered_pct", "Đã tới điểm trú", "#2563eb"),
        ("pending_pct", "Chưa an toàn / di chuyển", "#f59e0b"),
        ("stranded_danger_pct", "Cô lập nguy hiểm", "#dc2626"),
    ]
    for col, lbl, clr in state_specs:
        ax.plot(hours, t2[f"{col}_mean"], color=clr, linewidth=2.0, label=f"{lbl} (TH2)")
        ax.plot(hours, t1[f"{col}_mean"], color=clr, linewidth=1.2, linestyle="--", alpha=0.8)
    ax.plot([], [], color="#475569", linewidth=1.2, linestyle="--", label="Nét đứt: TH1 (đối chứng)")

    ax_w = ax.twinx()
    ax_w.plot(hours, t1["water_level_m_mean"], color="#0284c7", linewidth=1.4, linestyle=":", alpha=0.75, label="Mực nước Kim Long (m)")
    ax_w.set_ylabel("Mực nước Kim Long (m)", color="#0369a1", fontsize=8.8)
    ax_w.tick_params(axis="y", colors="#0369a1")
    ax_w.set_ylim(2.4, 5.5)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(5, 20)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Giờ địa phương (UTC+7)")
    ax.set_ylabel("Tỷ lệ dân cư (% trên 3.656 người)")
    ax.set_title("a. Bốn trạng thái an toàn loại trừ nhau (trung bình 5 seed)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="center left", fontsize=7.6, framealpha=0.92)

    # Panel b: Stranded danger people over time (TH1 vs TH2 vs Oracle, mean ± SD)
    ax = axes[0, 1]
    for mode, ls, lw in (
        ("case1_official_only", "-", 2.0),
        ("with_cs_ml", "-", 2.2),
        ("with_cs_oracle", "--", 1.7),
    ):
        tb = ts_bundle[(flood, mode)]
        clr = MODE_COLORS[mode]
        mu = tb["stranded_danger_people_mean"]
        sd = tb["stranded_danger_people_sd"]
        ax.plot(hours, mu, color=clr, linestyle=ls, linewidth=lw, label=f"{MODE_LABELS_VI[mode]} (20h: {mu[-1]:.0f} người)")
        if mode != "with_cs_oracle":
            ax.fill_between(hours, np.maximum(0, mu - sd), mu + sd, color=clr, alpha=0.13)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(5, 20)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Giờ địa phương (UTC+7)")
    ax.set_ylabel("Số người cô lập nguy hiểm (người)")
    ax.set_title("b. Số người cô lập nguy hiểm theo giờ (trung bình ± SD 5 seed)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left" if flood == "oct2025" else "lower left", fontsize=8.0, framealpha=0.93)

    # Panel c: Cumulative primary metric danger_person_minutes (mean + min-max band)
    ax = axes[1, 0]
    for mode, ls, lw in (
        ("case1_official_only", "-", 2.1),
        ("with_cs_ml", "-", 2.2),
        ("with_cs_oracle", "--", 1.8),
    ):
        tb = ts_bundle[(flood, mode)]
        clr = MODE_COLORS[mode]
        mu = tb["danger_person_minutes_mean"] / 1000.0
        lo = tb["danger_person_minutes_min"] / 1000.0
        hi = tb["danger_person_minutes_max"] / 1000.0
        ax.plot(hours, mu, color=clr, linestyle=ls, linewidth=lw, label=f"{MODE_LABELS_VI[mode]} ({mu[-1]:.1f}k)")
        if mode != "with_cs_oracle":
            ax.fill_between(hours, lo, hi, color=clr, alpha=0.12)

    red_ml_mean = p_sub["dpm_reduction_ml"].mean()
    red_ml_pct = p_sub["dpm_reduction_ml_pct"].mean()
    red_or_mean = p_sub["dpm_reduction_oracle"].mean()
    red_or_pct = p_sub["dpm_reduction_oracle_pct"].mean()
    ax.text(
        0.03,
        0.54,
        f"Giảm trung bình (n = 5 cặp):\n"
        f"• TH1 − TH2: {red_ml_mean:,.0f} người-phút ({red_ml_pct:.2f}%)\n"
        f"• TH1 − Oracle: {red_or_mean:,.0f} người-phút ({red_or_pct:.2f}%)",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(5, 20)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Giờ địa phương (UTC+7)")
    ax.set_ylabel("Lũy kế người-phút nguy hiểm (nghìn)")
    ax.set_title("c. Chỉ số chính danger_person_minutes (TB & khoảng min–max)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.93)

    # Panel d: Paired seed-by-seed breakdown (explicitly marking seed 42* from Phase 3)
    ax = axes[1, 1]
    x = np.arange(len(p_sub))
    w = 0.26
    b1 = ax.bar(x - w, p_sub["dpm_th1"] / 1000.0, width=w, color=MODE_COLORS["case1_official_only"], label="TH1")
    b2 = ax.bar(x, p_sub["dpm_th2"] / 1000.0, width=w, color=MODE_COLORS["with_cs_ml"], label="TH2 (ML)")
    bo = ax.bar(x + w, p_sub["dpm_oracle"] / 1000.0, width=w, color=MODE_COLORS["with_cs_oracle"], alpha=0.88, label="Oracle (phụ)")

    ymax = float(p_sub[["dpm_th1", "dpm_th2", "dpm_oracle"]].max().max()) / 1000.0
    for idx, row in enumerate(p_sub.itertuples()):
        top_y = max(row.dpm_th1, row.dpm_th2, row.dpm_oracle) / 1000.0
        ax.text(
            idx,
            top_y + ymax * 0.025,
            f"−{row.dpm_reduction_ml / 1000.0:.1f}k\n(−{row.dpm_reduction_ml_pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1d4ed8",
        )

    seed_labels = [f"Seed {s}*" if s == 42 else f"Seed {s}" for s in p_sub["sim_seed"]]
    ax.set_xticks(x)
    ax.set_xticklabels(seed_labels)
    ax.set_ylim(0, ymax * 1.19)
    ax.set_ylabel("Tổng người-phút nguy hiểm lúc 20h (nghìn)")
    ax.set_title("d. Đối chiếu từng cặp 5 seed (*seed 42 dùng rà soát Pha 3)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", ncol=3, fontsize=8.0, framealpha=0.93)

    fig.suptitle(
        f"An toàn con người và thời gian cô lập nguy hiểm — {FLOOD_LABELS_VI[flood]}",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_03_awareness_and_stakes(
    ts_bundle: dict[tuple[str, str], dict[str, np.ndarray]],
    runs_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    base = runs_df[runs_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), dpi=300, facecolor="white")
    xticks = [5, 8, 11, 14, 17, 20]
    xtick_labels = [f"{h:02d}h" for h in xticks]

    # Panel a: Awareness trajectories for oct2025 & nov2023 (TH1 vs TH2 vs Oracle)
    ax = axes[0, 0]
    flood_styles = [
        ("oct2025", "#2563eb", "#64748b", "27/10/2025"),
        ("nov2023", "#dc2626", "#9ca3af", "15/11/2023"),
    ]
    for flood, c_ml, c_th1, fl_lbl in flood_styles:
        t1 = ts_bundle[(flood, "case1_official_only")]
        t2 = ts_bundle[(flood, "with_cs_ml")]
        to = ts_bundle[(flood, "with_cs_oracle")]
        hrs = t1["hours"]
        ax.plot(hrs, t2["awareness_pct_mean"], color=c_ml, linewidth=2.1, label=f"{fl_lbl} · TH2 ({t2['awareness_pct_mean'][-1]:.1f}%)")
        ax.plot(hrs, t1["awareness_pct_mean"], color=c_th1, linewidth=1.6, linestyle="--", label=f"{fl_lbl} · TH1 ({t1['awareness_pct_mean'][-1]:.1f}%)")
        ax.plot(hrs, to["awareness_pct_mean"], color=c_ml, linewidth=1.2, linestyle=":", alpha=0.85, label=f"{fl_lbl} · Oracle ({to['awareness_pct_mean'][-1]:.1f}%)")

        # Mark in-window official bulletins along top/bottom edge subtly
        bul = pd.read_csv(OFFICIAL_BULLETINS_PATHS[flood])
        in_win = bul[(bul["issued_min"] >= 0) & (bul["issued_min"] <= 900)]
        for imin in in_win["issued_min"]:
            ax.axvline(SIM_START_HOUR_VN + float(imin) / 60.0, color=c_ml, alpha=0.14, linewidth=0.9)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(5, 20)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Giờ địa phương (UTC+7; vạch mờ: bản tin chính thức)")
    ax.set_ylabel("Tỷ lệ nhận thức nguy cơ (% dân cư)")
    ax.set_title("a. Diễn biến nhận thức nguy cơ theo giờ (trung bình 5 seed)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # Panel b: Activated incident funnel (help_shelter & all incidents: detected -> reached -> resolved, pooled 5 seeds)
    ax = axes[0, 1]
    categories = [
        ("oct2025", "hs", "10/2025\nCứu hộ"),
        ("oct2025", "all", "10/2025\nTất cả ca"),
        ("nov2023", "hs", "11/2023\nCứu hộ"),
        ("nov2023", "all", "11/2023\nTất cả ca"),
    ]
    x = np.arange(len(categories))
    w = 0.25
    for m_idx, mode in enumerate(SIM_MODES):
        det_rates, rch_rates, res_rates = [], [], []
        for flood, kind, _ in categories:
            sub = base[(base["flood_scenario"] == flood) & (base["sim_mode"] == mode)]
            if kind == "hs":
                act = sub["hs_activated"].sum()
                det_rates.append(_safe_pct(sub["hs_detected"].sum(), act))
                rch_rates.append(_safe_pct(sub["hs_reached"].sum(), act))
                res_rates.append(_safe_pct(sub["hs_resolved"].sum(), act))
            else:
                act = sub["incidents_activated"].sum()
                det_rates.append(_safe_pct(sub["incidents_detected"].sum(), act))
                rch_rates.append(_safe_pct(sub["incidents_reached"].sum(), act))
                res_rates.append(_safe_pct(sub["incidents_resolved"].sum(), act))
        pos = x + (m_idx - 1) * w
        clr = MODE_COLORS[mode]
        ax.bar(pos, det_rates, width=w, color=clr, alpha=0.32, edgecolor=clr, linewidth=0.9)
        ax.bar(pos, rch_rates, width=w, color=clr, alpha=0.62, edgecolor=clr, linewidth=0.9)
        bars = ax.bar(pos, res_rates, width=w, color=clr, alpha=0.96, label=MODE_LABELS_VI[mode])
        for b, d_r, c_r in zip(bars, det_rates, res_rates):
            ax.text(b.get_x() + b.get_width() / 2, d_r + 1.2, f"{d_r:.0f}%", ha="center", va="bottom", fontsize=7.0, color=clr)
            ax.text(b.get_x() + b.get_width() / 2, c_r / 2, f"{c_r:.0f}%", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in categories])
    ax.set_ylim(0, 72)
    ax.set_ylabel("Tỷ lệ trên tổng ca kích hoạt (%)")
    ax.set_title("b. Phễu sự cố: Phát hiện (nhạt) → Tiếp cận (vừa) → Xong (đậm)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    # Panel c: Vulnerable households (pooled across 5 seeds, separated by flood)
    ax = axes[1, 0]
    stages = ["Phát hiện", "Tiếp cận", "Cứu an toàn"]
    x_v = np.arange(len(stages) * 2)  # 3 stages for oct2025, 3 stages for nov2023
    w_v = 0.25
    for m_idx, mode in enumerate(SIM_MODES):
        vals, labels_txt = [], []
        for flood in FLOOD_SCENARIOS:
            sub = base[(base["flood_scenario"] == flood) & (base["sim_mode"] == mode)]
            need = int(sub["vulnerable_hh_needed"].sum())
            for col in ("vulnerable_hh_detected", "vulnerable_hh_reached", "vulnerable_hh_rescued"):
                cnt = int(sub[col].sum())
                vals.append(_safe_pct(cnt, need))
                labels_txt.append(f"{cnt}/{need}")
        pos = x_v + (m_idx - 1) * w_v
        bars = ax.bar(pos, vals, width=w_v, color=MODE_COLORS[mode], label=MODE_LABELS_VI[mode])
        for b, v, txt in zip(bars, vals, labels_txt):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}%\n({txt})", ha="center", va="bottom", fontsize=6.5)

    ax.axvline(2.5, color="#94a3b8", linestyle="-", linewidth=1.0)
    ax.set_xticks(x_v)
    ax.set_xticklabels([f"{st}\n(10/2025)" for st in stages] + [f"{st}\n(11/2023)" for st in stages], fontsize=7.8)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Tỷ lệ trên hộ dễ tổn thương cần cứu (%)")
    ax.set_title("c. Hộ dễ tổn thương (gộp tổng 5 seed; mẫu số = hộ từng cần cứu)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    # Panel d: Critical roads (pooled across 5 seeds, separated by flood)
    ax = axes[1, 1]
    c_stages = ["Phát hiện bị cắt", "Tiếp cận chốt đường"]
    x_c = np.arange(len(c_stages) * 2)
    w_c = 0.25
    for m_idx, mode in enumerate(SIM_MODES):
        vals, labels_txt = [], []
        for flood in FLOOD_SCENARIOS:
            sub = base[(base["flood_scenario"] == flood) & (base["sim_mode"] == mode)]
            cut = int(sub["critical_roads_cut"].sum())
            for col in ("critical_roads_detected", "critical_roads_reached"):
                cnt = int(sub[col].sum())
                vals.append(_safe_pct(cnt, cut))
                labels_txt.append(f"{cnt}/{cut}")
        pos = x_c + (m_idx - 1) * w_c
        bars = ax.bar(pos, vals, width=w_c, color=MODE_COLORS[mode], label=MODE_LABELS_VI[mode])
        for b, v, txt in zip(bars, vals, labels_txt):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%\n({txt})", ha="center", va="bottom", fontsize=7.2)

    ax.axvline(1.5, color="#94a3b8", linestyle="-", linewidth=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{st}\n(10/2025)" for st in c_stages] + [f"{st}\n(11/2023)" for st in c_stages], fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Tỷ lệ trên số lượt đoạn xung yếu bị cắt (%)")
    ax.set_title("d. Bốn đoạn đường xung yếu (gộp 5 seed: 20 lượt 2025, 15 lượt 2023)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.93)

    fig.suptitle(
        "Nhận thức cộng đồng, phát hiện/tiếp cận sự cố và các mục tiêu trọng yếu (hộ dễ tổn thương & đường xung yếu)",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_04_economic_damage(
    ts_bundle: dict[tuple[str, str], dict[str, np.ndarray]],
    runs_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    base = runs_df[runs_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.0), dpi=300, facecolor="white")

    # Panel a: Stacked breakdown of economic damage (initial vs in-window, structure vs movable)
    ax = axes[0, 0]
    slots = [(fl, m) for fl in FLOOD_SCENARIOS for m in SIM_MODES]
    x = np.arange(len(slots))
    init_s, win_s, init_m, win_m, tot_v = [], [], [], [], []
    for fl, m in slots:
        sub = base[(base["flood_scenario"] == fl) & (base["sim_mode"] == m)]
        init_s.append(float(sub["initial_struct_damage_bvnd"].mean()))
        win_s.append(float(sub["window_struct_damage_bvnd"].mean()))
        init_m.append(float(sub["initial_movable_damage_bvnd"].mean()))
        win_m.append(float(sub["window_movable_damage_bvnd"].mean()))
        tot_v.append(float(sub["total_econ_damage_bvnd"].mean()))

    init_s_a = np.array(init_s)
    win_s_a = np.array(win_s)
    init_m_a = np.array(init_m)
    win_m_a = np.array(win_m)

    ax.bar(x, init_s_a, width=0.58, color="#334155", label="Kết cấu sẵn có lúc 05h")
    ax.bar(x, win_s_a, bottom=init_s_a, width=0.58, color="#64748b", label="Kết cấu tăng trong 15h")
    ax.bar(x, init_m_a, bottom=init_s_a + win_s_a, width=0.58, color="#d97706", label="Đồ đạc sẵn có lúc 05h")
    ax.bar(x, win_m_a, bottom=init_s_a + win_s_a + init_m_a, width=0.58, color="#fbbf24", label="Đồ đạc tăng trong 15h")
    for idx, tv in enumerate(tot_v):
        ax.text(idx, tv + 6.0, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.axvline(2.5, color="#94a3b8", linewidth=1.0)
    short_m = {"case1_official_only": "TH1", "with_cs_ml": "TH2", "with_cs_oracle": "Oracle"}
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short_m[m]}\n({FLOOD_SHORT_VI[fl]})" for fl, m in slots], fontsize=7.8)
    ax.set_ylim(0, max(tot_v) * 1.18)
    ax.set_ylabel(f"Thiệt hại lũy kế lúc 20h (tỷ VND · {ECONOMIC_PRICE_BASE_YEAR})")
    ax.set_title("a. Cơ cấu thiệt hại JRC theo đầu kỳ 05h và trong 15h (TB 5 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.94)

    # Panel b: Structural damage exact paired parity check (TH1 vs TH2 and TH1 vs Oracle)
    ax = axes[0, 1]
    s_min = float(paired_df["struct_damage_bvnd_th1"].min()) * 0.92
    s_max = float(paired_df["struct_damage_bvnd_th1"].max()) * 1.05
    ax.plot([s_min, s_max], [s_min, s_max], color="#0f172a", linestyle="--", linewidth=1.2, label="Đường bằng nhau y = x")
    for fl, marker, clr in (("oct2025", "o", "#2563eb"), ("nov2023", "s", "#dc2626")):
        ps = paired_df[paired_df["flood_scenario"] == fl]
        ax.scatter(ps["struct_damage_bvnd_th1"], ps["struct_damage_bvnd_th2"], s=65, marker=marker, color=clr, zorder=4, label=f"TH2 vs TH1 ({FLOOD_SHORT_VI[fl]})")
        ax.scatter(ps["struct_damage_bvnd_th1"], ps["struct_damage_bvnd_oracle"], s=32, marker="^", facecolors="none", edgecolors="#0f766e", linewidths=1.3, zorder=5, label=f"Oracle vs TH1 ({FLOOD_SHORT_VI[fl]})")

    max_err_ml = float(paired_df["struct_max_abs_diff_ml_301ticks"].max())
    max_err_or = float(paired_df["struct_max_abs_diff_oracle_301ticks"].max())
    ax.text(
        0.04,
        0.74,
        f"Kiểm chứng trên cả 10 cặp × 301 mốc:\n"
        f"• max |Kết cấu TH1 − TH2| = {max_err_ml:.2e} tỷ\n"
        f"• max |Kết cấu TH1 − Oracle| = {max_err_or:.2e} tỷ\n"
        f"(Khớp tuyệt đối — tin báo không làm đổi kết cấu)",
        transform=ax.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f0fdf4", "edgecolor": "#16a34a"},
    )
    ax.set_xlim(s_min, s_max)
    ax.set_ylim(s_min, s_max)
    ax.set_xlabel("Thiệt hại kết cấu TH1 (tỷ VND)")
    ax.set_ylabel("Thiệt hại kết cấu TH2 / Oracle (tỷ VND)")
    ax.set_title("b. Kiểm chứng bằng nhau tuyệt đối thiệt hại kết cấu từng cặp", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    # Panel c: Paired economic damage reduction (TH1 - TH2 & TH1 - Oracle) in million VND
    ax = axes[1, 0]
    x_s = np.arange(len(SIM_SEEDS))
    w_s = 0.20
    oct_p = paired_df[paired_df["flood_scenario"] == "oct2025"].sort_values("sim_seed")
    nov_p = paired_df[paired_df["flood_scenario"] == "nov2023"].sort_values("sim_seed")

    ax.bar(x_s - 1.5 * w_s, oct_p["econ_reduction_ml_bvnd"] * 1000.0, width=w_s, color="#2563eb", label="10/2025 · TH1−TH2")
    ax.bar(x_s - 0.5 * w_s, oct_p["econ_reduction_oracle_bvnd"] * 1000.0, width=w_s, color="#0f766e", label="10/2025 · TH1−Oracle")
    ax.bar(x_s + 0.5 * w_s, nov_p["econ_reduction_ml_bvnd"] * 1000.0, width=w_s, color="#f97316", label="11/2023 · TH1−TH2")
    ax.bar(x_s + 1.5 * w_s, nov_p["econ_reduction_oracle_bvnd"] * 1000.0, width=w_s, color="#a855f7", label="11/2023 · TH1−Oracle")
    ax.axhline(0.0, color="#334155", linewidth=0.9)

    ymax_c = float(
        max(
            oct_p["econ_reduction_ml_bvnd"].max(),
            oct_p["econ_reduction_oracle_bvnd"].max(),
            nov_p["econ_reduction_ml_bvnd"].max(),
            nov_p["econ_reduction_oracle_bvnd"].max(),
        )
    ) * 1000.0
    ymin_c = float(
        min(
            0.0,
            oct_p["econ_reduction_ml_bvnd"].min(),
            oct_p["econ_reduction_oracle_bvnd"].min(),
            nov_p["econ_reduction_ml_bvnd"].min(),
            nov_p["econ_reduction_oracle_bvnd"].min(),
        )
    ) * 1000.0
    ax.text(
        0.03,
        0.82,
        f"TB 10/2025: TH1−TH2 = {oct_p['econ_reduction_ml_bvnd'].mean()*1000:.1f} triệu VND ({oct_p['econ_reduction_ml_pct'].mean():.3f}%)\n"
        f"TB 11/2023: TH1−TH2 = {nov_p['econ_reduction_ml_bvnd'].mean()*1000:.1f} triệu VND ({nov_p['econ_reduction_ml_pct'].mean():.4f}%)",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"Seed {s}*" if s == 42 else f"Seed {s}" for s in SIM_SEEDS])
    ax.set_ylim(ymin_c - 18.0, ymax_c * 1.36)
    ax.set_ylabel("Giảm thiệt hại đồ đạc (triệu VND)")
    ax.set_title("c. Chênh lệch thiệt hại tài sản từng cặp (tất cả đến từ kê đồ)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.93)

    # Panel d: Cumulative economic damage & movable saved trajectories over time
    ax = axes[1, 1]
    hours = ts_bundle[("oct2025", "case1_official_only")]["hours"]
    for fl, clr, fl_lbl in (("oct2025", "#2563eb", "27/10/2025"), ("nov2023", "#dc2626", "15/11/2023")):
        t2 = ts_bundle[(fl, "with_cs_ml")]
        ax.plot(hours, t2["total_econ_damage_bvnd_mean"], color=clr, linewidth=2.1, label=f"Tổng thiệt hại {fl_lbl} ({t2['total_econ_damage_bvnd_mean'][-1]:.1f} tỷ)")
        ax.plot(hours, t2["movable_saved_bvnd_mean"], color=clr, linewidth=1.8, linestyle="--", label=f"Đồ tránh được {fl_lbl} ({t2['movable_saved_bvnd_mean'][-1]:.2f} tỷ)")

    ax.set_xticks([5, 8, 11, 14, 17, 20])
    ax.set_xticklabels(["05h", "08h", "11h", "14h", "17h", "20h"])
    ax.set_xlim(5, 20)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Giờ địa phương (UTC+7)")
    ax.set_ylabel(f"Giá trị lũy kế (tỷ VND · {ECONOMIC_PRICE_BASE_YEAR})")
    ax.set_title("d. TH2 · Tổng thiệt hại và tổn thất tránh được nhờ kê đồ", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.93)

    fig.suptitle(
        f"Thiệt hại kinh tế theo JRC 2017 & Parker 2007 (mẫu {NB_HOUSEHOLDS:,} hộ · "
        f"kết cấu {JRC_STRUCT_MAX_VND_PER_M2/1e6:.2f} tr/m², đồ đạc {JRC_CONTENT_MAX_VND_PER_M2/1e6:.3f} tr/m², giá {ECONOMIC_PRICE_BASE_YEAR})",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_05_movable_by_zone(
    zones_df: pd.DataFrame,
    zone_agg_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    base_z = zones_df[zones_df["experiment_group"].isin(["main_core", "oracle_ref"])].copy()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.0), dpi=300, facecolor="white")
    z_order = list(SUBZONES)
    z_labels = [SUBZONE_LABELS_VI[z] for z in z_order]
    x = np.arange(len(z_order))

    # Panels a & b: Movable damage (initial + window) and movable saved by zone for oct2025 & nov2023 (TH2 shown + TH1 total marker)
    for idx_fl, (flood, panel_lbl) in enumerate([("oct2025", "a. Lũ 27/10/2025"), ("nov2023", "b. Lũ 15/11/2023")]):
        ax = axes[0, idx_fl]
        sub2 = zone_agg_df[(zone_agg_df["flood_scenario"] == flood) & (zone_agg_df["sim_mode"] == "with_cs_ml")].set_index("subzone").loc[z_order]
        sub1 = zone_agg_df[(zone_agg_df["flood_scenario"] == flood) & (zone_agg_df["sim_mode"] == "case1_official_only")].set_index("subzone").loc[z_order]

        w = 0.34
        im2 = sub2["initial_movable_damage_bvnd_mean"].to_numpy()
        wm2 = sub2["window_movable_damage_bvnd_mean"].to_numpy()
        sv2 = sub2["movable_saved_bvnd_mean"].to_numpy()
        sv1 = sub1["movable_saved_bvnd_mean"].to_numpy()

        ax.bar(x - w / 2, im2, width=w, color="#b45309", label="TH2 · Thiệt hại đồ đạc lúc 05h")
        ax.bar(x - w / 2, wm2, bottom=im2, width=w, color="#f59e0b", label="TH2 · Thiệt hại đồ đạc tăng trong 15h")
        b_sv = ax.bar(x + w / 2, sv2, width=w, color="#10b981", label="Tổn thất tránh được · TH2")
        ax.scatter(x + w / 2, sv1, color="#0f172a", marker="_", s=140, linewidths=2.0, zorder=5, label="Tổn thất tránh được · TH1")

        for i in range(len(z_order)):
            ax.text(x[i] - w / 2, im2[i] + wm2[i] + 0.8, f"{im2[i]+wm2[i]:.2f}", ha="center", va="bottom", fontsize=7.6)
            ax.text(x[i] + w / 2, sv2[i] + 0.8, f"{sv2[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#047857", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(z_labels, fontsize=8.4)
        ax.set_ylim(0, float(np.max(im2 + wm2)) * 1.18)
        ax.set_ylabel("Giá trị (tỷ VND · Q4/2025)")
        ax.set_title(f"{panel_lbl}: Hư hại đồ đạc và phần tránh được theo vùng", fontweight="bold")
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.93)

    # Panel c: Paired gain in movable_saved (TH2 - TH1 and Oracle - TH1) by zone in million VND
    ax = axes[1, 0]
    w_g = 0.19
    offsets = [-1.5 * w_g, -0.5 * w_g, 0.5 * w_g, 1.5 * w_g]
    combos = [
        ("oct2025", "with_cs_ml", "#2563eb", "10/2025 · TH2 − TH1"),
        ("oct2025", "with_cs_oracle", "#0f766e", "10/2025 · Oracle − TH1"),
        ("nov2023", "with_cs_ml", "#f97316", "11/2023 · TH2 − TH1"),
        ("nov2023", "with_cs_oracle", "#a855f7", "11/2023 · Oracle − TH1"),
    ]
    for off, (fl, mode, clr, lbl) in zip(offsets, combos):
        means, sds = [], []
        for sz in z_order:
            p_m = base_z[(base_z["flood_scenario"] == fl) & (base_z["subzone"] == sz)].pivot(
                index="sim_seed", columns="sim_mode", values="movable_saved_bvnd"
            )
            diff_mvnd = (p_m[mode] - p_m["case1_official_only"]) * 1000.0
            means.append(float(diff_mvnd.mean()))
            sds.append(_sample_std(diff_mvnd))
        ax.bar(x + off, means, width=w_g, yerr=sds, capsize=2.5, color=clr, label=lbl, error_kw={"elinewidth": 1.0})

    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(z_labels, fontsize=8.4)
    ax.set_ylabel("Chênh lệch tổn thất tránh được (triệu VND)")
    ax.set_title("c. Chênh lệch tổn thất tránh được theo vùng (TB ± SD 5 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, fontsize=7.4, framealpha=0.93)

    # Panel d: Share of potential content damage avoided (%) vs Parker 40% cap
    ax = axes[1, 1]
    w_r = 0.21
    for idx_fl, (fl, mode, clr, lbl) in enumerate([
        ("oct2025", "case1_official_only", "#64748b", "10/2025 · TH1"),
        ("oct2025", "with_cs_ml", "#2563eb", "10/2025 · TH2"),
        ("nov2023", "case1_official_only", "#f59e0b", "11/2023 · TH1"),
        ("nov2023", "with_cs_ml", "#dc2626", "11/2023 · TH2"),
    ]):
        sub = zone_agg_df[(zone_agg_df["flood_scenario"] == fl) & (zone_agg_df["sim_mode"] == mode)].set_index("subzone").loc[z_order]
        vals = sub["movable_protected_pct_mean"].to_numpy()
        pos = x + (idx_fl - 1.5) * w_r
        bars = ax.bar(pos, vals, width=w_r, color=clr, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)

    ax.axhline(100.0 * PARKER_MOVABLE_SHARE, color="#0f766e", linestyle=":", linewidth=1.5, label="Trần kê đồ Parker (40%)")
    ax.set_xticks(x)
    ax.set_xticklabels(z_labels, fontsize=8.4)
    ax.set_ylim(0, 46)
    ax.set_ylabel("Tỷ lệ bảo vệ trên tổn thất đồ đạc tiềm năng (%)")
    ax.set_title("d. Hiệu quả bảo vệ đồ đạc theo vùng (so với trần 40%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.1, ncol=2, framealpha=0.93)

    fig.suptitle(
        "Thiệt hại đồ đạc và tổn thất tránh được nhờ kê đồ tại bốn khu vực ở Huế",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_06_field_response_and_ml_errors(
    pipeline_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), dpi=300, facecolor="white")

    # Panel a: Crowd report pipeline — Pre-GAMA audit vs In-GAMA execution (TH2 & Oracle, mean of 5 seeds)
    ax = axes[0, 0]
    p_idx = pipeline_df.set_index(["flood_scenario", "sim_mode"])
    stages = [
        ("Đúng loại\n(Pre-GAMA)", "audit_ml_correct_mean", "#10b981"),
        ("Sai loại\n(Pre-GAMA)", "audit_ml_misclassified_mean", "#f59e0b"),
        ("Dương giả FP\n(Pre-GAMA)", "audit_ml_false_alarm_fp_mean", "#ef4444"),
        ("Bỏ lọt FN\n(Pre-GAMA)", "audit_ml_missed_fn_mean", "#7c3aed"),
        ("Chặn quan sát\n(Trong GAMA)", "reports_suppressed_obs_mean", "#94a3b8"),
        ("Thực nhận MM\n(Trong GAMA)", "reports_received_mean", "#2563eb"),
        ("Gộp trùng\n(Trong GAMA)", "reports_dedup_merged_mean", "#0f766e"),
        ("Sau 20h\n(Trong GAMA)", "reports_after_window_mean", "#334155"),
    ]
    x_st = np.arange(len(stages))
    w_st = 0.36
    oct_vals = [float(p_idx.loc[("oct2025", "with_cs_ml"), col]) for _, col, _ in stages]
    nov_vals = [float(p_idx.loc[("nov2023", "with_cs_ml"), col]) for _, col, _ in stages]

    b_oct = ax.bar(x_st - w_st / 2, oct_vals, width=w_st, color="#2563eb", label="TH2 · 27/10/2025 (360 tin ứng viên)")
    b_nov = ax.bar(x_st + w_st / 2, nov_vals, width=w_st, color="#ea580c", alpha=0.88, label="TH2 · 15/11/2023 (360 tin ứng viên)")
    for b, v in zip(b_oct, oct_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1d4ed8")
    for b, v in zip(b_nov, nov_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#c2410c")

    max_a = max(oct_vals + nov_vals)
    ax.axvline(3.5, color="#334155", linestyle="--", linewidth=1.1)
    ax.text(1.5, max_a * 0.90, "Lọc ML (trước GAMA)", ha="center", fontsize=8.1, fontweight="bold", color="#334155")
    ax.text(5.7, max_a * 1.18, "Vận hành thực trong GAMA", ha="center", fontsize=8.1, fontweight="bold", color="#0f766e")

    # Place merged-into-non-crowd annotation in the wide open area above dedup & after-window bars
    nc_oct = float(p_idx.loc[("oct2025", "with_cs_ml"), "reports_merged_into_non_crowd_mean"])
    nc_nov = float(p_idx.loc[("nov2023", "with_cs_ml"), "reports_merged_into_non_crowd_mean"])
    ax.text(
        0.725,
        0.55,
        f"Tin cộng đồng gộp vào\nnhiệm vụ nguồn khác:\n• 10/2025: {nc_oct:.1f} tin/lượt\n• 11/2023: {nc_nov:.1f} tin/lượt",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks(x_st)
    ax.set_xticklabels([s[0] for s in stages], fontsize=7.2)
    ax.set_ylim(0, max_a * 1.28)
    ax.set_ylabel("Số tin trung bình / lượt (5 seed)")
    ax.set_title("a. Luồng tin cộng đồng: phân loại ML trước GAMA & bộ đếm thực trong GAMA", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.94)

    # Panel b: Response time (arrived missions) alongside pending unreached backlog & cancelled at 20h
    ax = axes[0, 1]
    slots = [(fl, m) for fl in FLOOD_SCENARIOS for m in SIM_MODES]
    x_b = np.arange(len(slots))
    resp_m = [float(p_idx.loc[k, "avg_response_min_mean"]) for k in slots]
    resp_sd = [float(p_idx.loc[k, "avg_response_min_sd"]) for k in slots]
    pend_m = [float(p_idx.loc[k, "pending_unreached_missions_mean"]) for k in slots]
    canc_m = [float(p_idx.loc[k, "cancelled_missions_mean"]) for k in slots]

    w_b = 0.34
    bars_r = ax.bar(
        x_b - w_b / 2,
        resp_m,
        yerr=resp_sd,
        capsize=2.5,
        width=w_b,
        color=[MODE_COLORS[m] for _, m in slots],
        label="Thời gian phản hồi TB (phút, ca đã tới)",
    )
    ax_p = ax.twinx()
    bars_p = ax_p.bar(
        x_b + w_b / 2,
        pend_m,
        width=w_b,
        color="#f59e0b",
        alpha=0.88,
        edgecolor="#b45309",
        label="Nhiệm vụ tồn chưa tới lúc 20h",
    )
    ax_p.bar(
        x_b + w_b / 2,
        canc_m,
        bottom=pend_m,
        width=w_b,
        color="#cbd5e1",
        edgecolor="#64748b",
        label="Nhiệm vụ hủy (xác nhận chéo)",
    )
    for b, v, s in zip(bars_r, resp_m, resp_sd):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 3.0, f"{v:.0f}p", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for b, p_v in zip(bars_p, pend_m):
        ax_p.text(b.get_x() + b.get_width() / 2, p_v / 2, f"{p_v:.0f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#78350f")

    ax.axvline(2.5, color="#94a3b8", linewidth=1.0)
    short_m = {"case1_official_only": "TH1", "with_cs_ml": "TH2", "with_cs_oracle": "Oracle"}
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"{short_m[m]}\n({FLOOD_SHORT_VI[fl]})" for fl, m in slots], fontsize=7.8)
    ax.set_ylim(0, max(v + s for v, s in zip(resp_m, resp_sd)) * 1.28)
    ax_p.set_ylim(0, max(p + c for p, c in zip(pend_m, canc_m)) * 1.32)
    ax.set_ylabel("Thời gian phản hồi TB (phút)")
    ax_p.set_ylabel("Số nhiệm vụ tồn / hủy lúc 20h", color="#b45309")
    ax_p.tick_params(axis="y", colors="#b45309")
    ax.set_title("b. Thời gian phản hồi (đã tới nơi) đi kèm tồn đọng chưa tới lúc 20h", fontweight="bold")
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_p.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3, framealpha=0.94)

    # Panel c: Field execution outcomes summing exactly to services_created
    ax = axes[1, 0]
    outcomes = [
        ("Hoàn thành đúng việc", "serve_completed_mean", "#10b981"),
        ("Chuyển việc tại chỗ (switch)", "switch_completed_mean", "#3b82f6"),
        ("Xác minh rỗng (verify_empty)", "verify_empty_trips_mean", "#ef4444"),
        ("Hủy sau xác nhận", "cancelled_missions_mean", "#94a3b8"),
        ("Hết nhu cầu (stale)", "stale_missions_mean", "#a78bfa"),
        ("Giao lại", "reassigned_missions_mean", "#0f766e"),
        ("Tồn chưa tới lúc 20h", "pending_unreached_missions_mean", "#f59e0b"),
    ]
    bottom = np.zeros(len(slots))
    for lbl, col, clr in outcomes:
        vals = np.array([float(p_idx.loc[k, col]) for k in slots])
        ax.bar(x_b, vals, bottom=bottom, width=0.56, color=clr, label=lbl)
        bottom += vals
    totals_arr = np.array([float(p_idx.loc[k, "services_created_mean"]) for k in slots])
    # Unfinished once reached, including missions awaiting another dispatch.
    other_arr = totals_arr - bottom
    if (other_arr < -1e-8).any():
        raise ValueError("Mission categories exceed the number of created missions.")
    other_arr = np.maximum(0.0, other_arr)
    ax.bar(x_b, other_arr, bottom=bottom, width=0.56, color="#cbd5e1", hatch="///", edgecolor="#64748b", linewidth=0.5, label="Đã tới, chưa kết thúc")
    bottom += other_arr
    for idx, tot in enumerate(bottom):
        ax.text(idx, tot + 18.0, f"{tot:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.axvline(2.5, color="#94a3b8", linewidth=1.0)
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"{short_m[m]}\n({FLOOD_SHORT_VI[fl]})" for fl, m in slots], fontsize=7.8)
    ax.set_ylim(0, float(np.max(bottom)) * 1.33)
    ax.set_ylabel("Số nhiệm vụ trung bình / lượt")
    ax.set_title("c. Kết quả và trạng thái nhiệm vụ lúc 20h", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, fontsize=6.7, framealpha=0.94)

    # Panel d: Team assignment (Official vs Contributor) and mission sources
    ax = axes[1, 1]
    off_v = np.array([float(p_idx.loc[k, "official_assigned_mean"]) for k in slots])
    con_v = np.array([float(p_idx.loc[k, "contributor_assigned_mean"]) for k in slots])
    pat_v = np.array([float(p_idx.loc[k, "patrol_missions_mean"]) for k in slots])
    cr_v = np.array([float(p_idx.loc[k, "crowd_missions_mean"]) for k in slots])
    fld_v = np.array([float(p_idx.loc[k, "field_missions_mean"]) for k in slots])
    bul_v = np.array([float(p_idx.loc[k, "bulletin_missions_mean"]) for k in slots])

    w_d = 0.34
    ax.bar(x_b - w_d / 2, off_v, width=w_d, color="#1e3a8a", label="Giao Official (40 đội)")
    ax.bar(x_b - w_d / 2, con_v, bottom=off_v, width=w_d, color="#38bdf8", label="Giao Contributor (60 TNV)")
    ax.bar(x_b + w_d / 2, pat_v, width=w_d, color="#64748b", label="Nguồn: Tuần tra")
    ax.bar(x_b + w_d / 2, fld_v + bul_v, bottom=pat_v, width=w_d, color="#a78bfa", label="Nguồn: Xác minh / Bản tin")
    ax.bar(x_b + w_d / 2, cr_v, bottom=pat_v + fld_v + bul_v, width=w_d, color="#f97316", label="Nguồn: Cộng đồng (ML/Oracle)")

    for idx in range(len(slots)):
        ax.text(x_b[idx] - w_d / 2, off_v[idx] + con_v[idx] + 15, f"{con_v[idx]:.0f}\nTNV", ha="center", va="bottom", fontsize=6.7, color="#0369a1")
        if cr_v[idx] > 0:
            ax.text(x_b[idx] + w_d / 2, pat_v[idx] + fld_v[idx] + bul_v[idx] + cr_v[idx] / 2, f"{cr_v[idx]:.0f}", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")

    ax.axvline(2.5, color="#94a3b8", linewidth=1.0)
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"{short_m[m]}\n({FLOOD_SHORT_VI[fl]})" for fl, m in slots], fontsize=7.8)
    ax.set_ylim(0, max(pat_v + fld_v + bul_v + cr_v) * 1.30)
    ax.set_ylabel("Số nhiệm vụ trung bình / lượt")
    ax.set_title("d. Phân công lực lượng (trái) và cơ cấu nguồn nhiệm vụ (phải)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, fontsize=7.0, framealpha=0.94)

    fig.suptitle(
        "Xử lý tin cộng đồng, phân công lực lượng và kết quả thực địa (trung bình 5 seed/trận)",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_07_sensitivity_forces(
    sens_contrib: pd.DataFrame,
    sens_p_accept: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2), dpi=300, facecolor="white")

    # Left column: nb_contributors (0, 30, 60, 100, 140) on 5 seeds
    c_vals = sens_contrib["param_value"].astype(int).to_numpy()
    ax = axes[0, 0]
    ax.errorbar(
        c_vals,
        sens_contrib["dpm_th1_mean"] / 1000.0,
        yerr=sens_contrib["dpm_th1_sd"] / 1000.0,
        marker="o",
        linewidth=2.0,
        capsize=3.5,
        color=MODE_COLORS["case1_official_only"],
        label="TH1 · Chính thức",
    )
    ax.errorbar(
        c_vals,
        sens_contrib["dpm_th2_mean"] / 1000.0,
        yerr=sens_contrib["dpm_th2_sd"] / 1000.0,
        marker="s",
        linewidth=2.1,
        capsize=3.5,
        color=MODE_COLORS["with_cs_ml"],
        label="TH2 · Cộng đồng + ML",
    )
    ax.axvline(NB_CONTRIBUTORS, color="#0f766e", linestyle=":", linewidth=1.4, label=f"Cơ sở ({NB_CONTRIBUTORS} TNV)")
    ax.set_xticks(c_vals)
    ax.set_xlabel("Số tình nguyện viên (nb_contributors)")
    ax.set_ylabel("Người-phút nguy hiểm (nghìn, TB ± SD)")
    ax.set_title("a. Độ nhạy quy mô TNV (oct2025, n = 5 seed, p = 0,80)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.93)

    ax = axes[1, 0]
    x_c = np.arange(len(c_vals))
    red_c = sens_contrib["dpm_reduction_mean"].to_numpy() / 1000.0
    sd_c = sens_contrib["dpm_reduction_sd"].to_numpy() / 1000.0
    pct_c = sens_contrib["dpm_reduction_pct_mean"].to_numpy()
    bar_clrs = ["#dc2626" if v < 0 else "#2563eb" for v in red_c]
    bars = ax.bar(x_c, red_c, yerr=sd_c, capsize=3.5, width=0.54, color=bar_clrs, alpha=0.82, edgecolor="#1e293b")
    all_c_pts: list[float] = []
    for idx, row in enumerate(sens_contrib.itertuples()):
        pts = [v / 1000.0 for v in json.loads(row.per_seed_dpm_reduction).values()]
        all_c_pts.extend(pts)
        jitter = np.linspace(-0.14, 0.14, len(pts))
        ax.scatter(np.full(len(pts), idx) + jitter, pts, color="#0f172a", s=22, zorder=5)
        if red_c[idx] >= 0:
            y_lbl = max(red_c[idx] + sd_c[idx], max(pts)) + 2.4
            va = "bottom"
        else:
            y_lbl = min(red_c[idx] - sd_c[idx], min(pts)) - 2.4
            va = "top"
        ax.text(idx, y_lbl, f"{red_c[idx]:+.1f}k\n({pct_c[idx]:+.2f}%)", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{c}\n(cơ sở)" if c == NB_CONTRIBUTORS else str(c) for c in c_vals])
    ax.set_ylim(min(min(red_c - sd_c), min(all_c_pts)) - 13.0, max(max(red_c + sd_c), max(all_c_pts)) + 15.0)
    ax.set_xlabel("Số tình nguyện viên (nb_contributors)")
    ax.set_ylabel("Mức giảm ghép cặp TH1 − TH2 (nghìn người-phút)")
    ax.set_title("b. Tác động ròng TH1 − TH2 theo quy mô TNV (chấm đen: 5 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)

    # Right column: p_accept_service (0.4, 0.6, 0.8, 1.0) on 5 seeds
    p_vals = sens_p_accept["param_value"].astype(float).to_numpy()
    ax = axes[0, 1]
    ax.errorbar(
        p_vals,
        sens_p_accept["dpm_th1_mean"] / 1000.0,
        yerr=sens_p_accept["dpm_th1_sd"] / 1000.0,
        marker="o",
        linewidth=2.0,
        capsize=3.5,
        color=MODE_COLORS["case1_official_only"],
        label="TH1 · Chính thức",
    )
    ax.errorbar(
        p_vals,
        sens_p_accept["dpm_th2_mean"] / 1000.0,
        yerr=sens_p_accept["dpm_th2_sd"] / 1000.0,
        marker="s",
        linewidth=2.1,
        capsize=3.5,
        color=MODE_COLORS["with_cs_ml"],
        label="TH2 · Cộng đồng + ML",
    )
    ax.axvline(P_ACCEPT_SERVICE, color="#0f766e", linestyle=":", linewidth=1.4, label=f"Cơ sở (p = {P_ACCEPT_SERVICE:.2f})")
    ax.set_xticks(p_vals)
    ax.set_xticklabels([f"{p:.2f}" for p in p_vals])
    ax.set_xlabel("Xác suất TNV chấp nhận điều phối (p_accept_service)")
    ax.set_ylabel("Người-phút nguy hiểm (nghìn, TB ± SD)")
    ax.set_title("c. Độ nhạy xác suất nhận việc TNV (oct2025, n = 5 seed, 60 TNV)", fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.93)

    ax = axes[1, 1]
    x_p = np.arange(len(p_vals))
    red_p = sens_p_accept["dpm_reduction_mean"].to_numpy() / 1000.0
    sd_p = sens_p_accept["dpm_reduction_sd"].to_numpy() / 1000.0
    pct_p = sens_p_accept["dpm_reduction_pct_mean"].to_numpy()
    ax.bar(x_p, red_p, yerr=sd_p, capsize=3.5, width=0.50, color="#2563eb", alpha=0.82, edgecolor="#1e293b")
    all_p_pts: list[float] = []
    for idx, row in enumerate(sens_p_accept.itertuples()):
        pts = [v / 1000.0 for v in json.loads(row.per_seed_dpm_reduction).values()]
        all_p_pts.extend(pts)
        jitter = np.linspace(-0.14, 0.14, len(pts))
        ax.scatter(np.full(len(pts), idx) + jitter, pts, color="#0f172a", s=22, zorder=5)
        ax.text(
            idx,
            max(red_p[idx] + sd_p[idx], max(pts)) + 2.4,
            f"{red_p[idx]:+.1f}k\n({pct_p[idx]:+.2f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax.set_xticks(x_p)
    ax.set_xticklabels([f"{p:.2f}\n(cơ sở)" if math.isclose(p, P_ACCEPT_SERVICE) else f"{p:.2f}" for p in p_vals])
    ax.set_ylim(min(0.0, float(np.min(red_p - sd_p)), min(all_p_pts)) - 8.0, max(max(red_p + sd_p), max(all_p_pts)) + 16.0)
    ax.set_xlabel("Xác suất TNV chấp nhận điều phối (p_accept_service)")
    ax.set_ylabel("Mức giảm ghép cặp TH1 − TH2 (nghìn người-phút)")
    ax.set_title("d. Tác động ròng TH1 − TH2 theo xác suất nhận việc (chấm đen: 5 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)

    fig.suptitle(
        "Phân tích độ nhạy lực lượng trên lũ 27/10/2025: quy mô tình nguyện viên và xác suất chấp nhận (n = 5 seed)",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sim_08_sensitivity_datum_and_delay(
    sens_offset: pd.DataFrame,
    sens_delay: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.0), dpi=300, facecolor="white")

    # Left column: Datum / water level offset (-0.30, 0.00, +0.30 m) on 3 paired seeds [42, 102, 202]
    offs = sens_offset["param_value"].astype(float).to_numpy()
    x_o = np.arange(len(offs))
    ax = axes[0, 0]
    w = 0.34
    b1 = ax.bar(
        x_o - w / 2,
        sens_offset["dpm_th1_mean"] / 1000.0,
        yerr=sens_offset["dpm_th1_sd"] / 1000.0,
        capsize=3.5,
        width=w,
        color=MODE_COLORS["case1_official_only"],
        label="TH1 · Chính thức",
    )
    b2 = ax.bar(
        x_o + w / 2,
        sens_offset["dpm_th2_mean"] / 1000.0,
        yerr=sens_offset["dpm_th2_sd"] / 1000.0,
        capsize=3.5,
        width=w,
        color=MODE_COLORS["with_cs_ml"],
        label="TH2 · Cộng đồng + ML",
    )
    for i, row in enumerate(sens_offset.itertuples()):
        top = max(row.dpm_th1_mean + row.dpm_th1_sd, row.dpm_th2_mean + row.dpm_th2_sd) / 1000.0
        ax.text(
            i,
            top + 14.0,
            f"Thiệt hại TH2: {row.total_econ_th2_bvnd_mean:.1f} tỷ",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#475569",
        )
    ax.set_xticks(x_o)
    ax.set_xticklabels([f"{v:+.2f} m\n(cơ sở)" if math.isclose(v, 0.0) else f"{v:+.2f} m" for v in offs])
    ax.set_ylim(0, float((sens_offset["dpm_th1_mean"] + sens_offset["dpm_th1_sd"]).max()) / 1000.0 * 1.18)
    ax.set_ylabel("Người-phút nguy hiểm (nghìn, TB ± SD)")
    ax.set_title("a. Sai lệch cao trình mặt nước ±0,30 m (oct2025, n = 3 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.93)

    ax = axes[1, 0]
    red_o = sens_offset["dpm_reduction_mean"].to_numpy() / 1000.0
    sd_o = sens_offset["dpm_reduction_sd"].to_numpy() / 1000.0
    pct_o = sens_offset["dpm_reduction_pct_mean"].to_numpy()
    ax.bar(x_o, red_o, yerr=sd_o, capsize=3.5, width=0.46, color="#0f766e", alpha=0.84, edgecolor="#1e293b")
    for idx, row in enumerate(sens_offset.itertuples()):
        pts = [v / 1000.0 for v in json.loads(row.per_seed_dpm_reduction).values()]
        jitter = np.linspace(-0.11, 0.11, len(pts))
        ax.scatter(np.full(len(pts), idx) + jitter, pts, color="#0f172a", s=28, zorder=5)
        ax.text(
            idx,
            max(red_o[idx] + sd_o[idx], max(pts)) + 2.0,
            f"{red_o[idx]:+.1f}k ({pct_o[idx]:+.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_xticks(x_o)
    ax.set_xticklabels([f"{v:+.2f} m" for v in offs])
    ax.set_ylim(0, max(red_o + sd_o) + 18.0)
    ax.set_xlabel("Độ lệch cao trình nước (water_level_offset_m)")
    ax.set_ylabel("Mức giảm ghép cặp TH1 − TH2 (nghìn người-phút)")
    ax.set_title("b. Mức giảm TH1 − TH2 theo sai lệch cao trình (3 seed: 42, 102, 202)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)

    # Right column: Reporting delay profile (fast / base / slow) on 3 paired seeds [42, 102, 202]
    d_order = list(SENSITIVITY_DELAY_PROFILES)
    sd_df = sens_delay.set_index("param_value").loc[d_order].reset_index()
    x_d = np.arange(len(d_order))
    ax = axes[0, 1]
    th1_ref = float(sd_df["dpm_th1_mean"].iloc[0]) / 1000.0
    th1_sd = float(sd_df["dpm_th1_sd"].iloc[0]) / 1000.0
    ax.axhspan(th1_ref - th1_sd, th1_ref + th1_sd, color=MODE_COLORS["case1_official_only"], alpha=0.10)
    ax.axhline(th1_ref, color=MODE_COLORS["case1_official_only"], linestyle="--", linewidth=1.8, label=f"TH1 dùng lại cơ sở ({th1_ref:.1f}k ± {th1_sd:.1f}k)")
    bars_d = ax.bar(
        x_d,
        sd_df["dpm_th2_mean"] / 1000.0,
        yerr=sd_df["dpm_th2_sd"] / 1000.0,
        capsize=3.5,
        width=0.46,
        color=MODE_COLORS["with_cs_ml"],
        alpha=0.86,
        label="TH2 · Cộng đồng + ML",
    )
    for idx, row in enumerate(sd_df.itertuples()):
        ax.text(
            idx,
            (row.dpm_th2_mean + row.dpm_th2_sd) / 1000.0 + 8.0,
            f"{row.dpm_th2_mean/1000.0:.1f}k\n({row.pending_unreached_th2_mean:.0f} nhiệm vụ tồn)",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_xticks(x_d)
    ax.set_xticklabels([DELAY_LABELS_VI[k] for k in d_order])
    ax.set_ylim(0, (th1_ref + th1_sd) * 1.24)
    ax.set_ylabel("Người-phút nguy hiểm (nghìn, TB ± SD)")
    ax.set_title("c. Độ nhạy độ trễ báo tin cộng đồng (oct2025, n = 3 seed)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7.9, framealpha=0.94)

    ax = axes[1, 1]
    red_d = sd_df["dpm_reduction_mean"].to_numpy() / 1000.0
    sd_d = sd_df["dpm_reduction_sd"].to_numpy() / 1000.0
    pct_d = sd_df["dpm_reduction_pct_mean"].to_numpy()
    ax.bar(x_d, red_d, yerr=sd_d, capsize=3.5, width=0.46, color="#2563eb", alpha=0.84, edgecolor="#1e293b")
    for idx, row in enumerate(sd_df.itertuples()):
        pts = [v / 1000.0 for v in json.loads(row.per_seed_dpm_reduction).values()]
        jitter = np.linspace(-0.11, 0.11, len(pts))
        ax.scatter(np.full(len(pts), idx) + jitter, pts, color="#0f172a", s=28, zorder=5)
        ax.text(
            idx,
            max(red_d[idx] + sd_d[idx], max(pts)) + 2.0,
            f"{red_d[idx]:+.1f}k ({pct_d[idx]:+.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_xticks(x_d)
    ax.set_xticklabels([DELAY_LABELS_VI[k] for k in d_order])
    ax.set_ylim(0, max(red_d + sd_d) + 18.0)
    ax.set_xlabel("Hồ sơ độ trễ báo tin (delay_profile)")
    ax.set_ylabel("Mức giảm ghép cặp TH1 − TH2 (nghìn người-phút)")
    ax.set_title("d. Mức giảm TH1 − TH2 theo độ trễ báo tin (3 seed: 42, 102, 202)", fontweight="bold")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)

    fig.suptitle(
        "Phân tích độ nhạy sai lệch cao trình mặt nước (±0,30 m) và độ trễ báo tin trên lũ 27/10/2025 (cùng 3 seed ghép cặp)",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def run_analysis(
    manifest_path: Path = RUN_MANIFEST_PHASE4_PATH,
    logs_root: Path = SIM_LOGS_PHASE4_DIR,
    audit_dir: Path = EVENT_AUDIT_DIR,
    out_tables_dir: Path = PHASE4_RESULTS_DIR,
    out_figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full Phase 4 statistical aggregation and generate sim_01..sim_08 at 300 DPI."""
    ensure_directories()
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    out_figures_dir.mkdir(parents=True, exist_ok=True)
    _setup_mpl_style()

    runs_df, zones_df = load_enriched_runs(
        manifest_path=manifest_path,
        logs_root=logs_root,
        audit_dir=audit_dir,
    )
    paired_df = build_paired_baseline_diffs(runs_df, logs_root=logs_root)
    flood_agg_df = build_flood_aggregate_summary(runs_df, paired_df)
    zone_agg_df = build_zone_aggregate_summary(zones_df)
    pipeline_df = build_ml_pipeline_summary(runs_df)
    sens_tables = build_all_sensitivity_tables(runs_df)
    ts_bundle = _load_baseline_timeseries_bundle(runs_df, logs_root=logs_root)

    # Save all summary CSV tables
    table_paths = {
        "runs_summary": out_tables_dir / "runs_summary.csv",
        "paired_baseline_diffs": out_tables_dir / "paired_baseline_diffs.csv",
        "flood_aggregate_summary": out_tables_dir / "flood_aggregate_summary.csv",
        "zone_aggregate_summary": out_tables_dir / "zone_aggregate_summary.csv",
        "ml_error_and_pipeline_summary": out_tables_dir / "ml_error_and_pipeline_summary.csv",
        "sensitivity_contributors_summary": out_tables_dir / "sensitivity_contributors_summary.csv",
        "sensitivity_p_accept_summary": out_tables_dir / "sensitivity_p_accept_summary.csv",
        "sensitivity_offset_summary": out_tables_dir / "sensitivity_offset_summary.csv",
        "sensitivity_delay_summary": out_tables_dir / "sensitivity_delay_summary.csv",
    }
    runs_df.to_csv(table_paths["runs_summary"], index=False, lineterminator="\n")
    paired_df.to_csv(table_paths["paired_baseline_diffs"], index=False, lineterminator="\n")
    flood_agg_df.to_csv(table_paths["flood_aggregate_summary"], index=False, lineterminator="\n")
    zone_agg_df.to_csv(table_paths["zone_aggregate_summary"], index=False, lineterminator="\n")
    pipeline_df.to_csv(table_paths["ml_error_and_pipeline_summary"], index=False, lineterminator="\n")
    sens_tables["contributors"].to_csv(table_paths["sensitivity_contributors_summary"], index=False, lineterminator="\n")
    sens_tables["p_accept"].to_csv(table_paths["sensitivity_p_accept_summary"], index=False, lineterminator="\n")
    sens_tables["offset"].to_csv(table_paths["sensitivity_offset_summary"], index=False, lineterminator="\n")
    sens_tables["delay"].to_csv(table_paths["sensitivity_delay_summary"], index=False, lineterminator="\n")

    # Generate all 8 figures (300 DPI)
    fig_paths = {
        k: out_figures_dir / v.name for k, v in SIM_FIGURE_PATHS.items()
    }
    _plot_human_safety_flood("oct2025", ts_bundle, paired_df, fig_paths["sim_01"])
    _plot_human_safety_flood("nov2023", ts_bundle, paired_df, fig_paths["sim_02"])
    _plot_sim_03_awareness_and_stakes(ts_bundle, runs_df, fig_paths["sim_03"])
    _plot_sim_04_economic_damage(ts_bundle, runs_df, paired_df, fig_paths["sim_04"])
    _plot_sim_05_movable_by_zone(zones_df, zone_agg_df, fig_paths["sim_05"])
    _plot_sim_06_field_response_and_ml_errors(pipeline_df, fig_paths["sim_06"])
    _plot_sim_07_sensitivity_forces(sens_tables["contributors"], sens_tables["p_accept"], fig_paths["sim_07"])
    _plot_sim_08_sensitivity_datum_and_delay(sens_tables["offset"], sens_tables["delay"], fig_paths["sim_08"])

    # Build structured JSON summary of headline findings
    findings: dict[str, Any] = {
        "total_runs": int(len(runs_df)),
        "model_sha256_lf": str(runs_df["model_sha256_lf"].iloc[0]),
        "price_base_year": ECONOMIC_PRICE_BASE_YEAR,
        "max_struct_diff_across_all_baseline_pairs": float(
            max(
                paired_df["struct_max_abs_diff_ml_301ticks"].max(),
                paired_df["struct_max_abs_diff_oracle_301ticks"].max(),
            )
        ),
        "baseline_by_flood": {},
        "sensitivity": {
            name: df[["param_value", "n_seeds", "dpm_th1_mean", "dpm_th2_mean", "dpm_reduction_mean", "dpm_reduction_pct_mean", "seeds_positive_gain"]].to_dict(orient="records")
            for name, df in sens_tables.items()
        },
    }
    for flood in FLOOD_SCENARIOS:
        p_sub = paired_df[paired_df["flood_scenario"] == flood]
        p_ex42 = p_sub[~p_sub["is_phase3_tuning_seed"]]
        findings["baseline_by_flood"][flood] = {
            "dpm_th1_mean": float(p_sub["dpm_th1"].mean()),
            "dpm_th2_mean": float(p_sub["dpm_th2"].mean()),
            "dpm_oracle_mean": float(p_sub["dpm_oracle"].mean()),
            "dpm_reduction_ml_mean": float(p_sub["dpm_reduction_ml"].mean()),
            "dpm_reduction_ml_sd": _sample_std(p_sub["dpm_reduction_ml"]),
            "dpm_reduction_ml_pct_mean": float(p_sub["dpm_reduction_ml_pct"].mean()),
            "dpm_reduction_ml_mean_ex_s42": float(p_ex42["dpm_reduction_ml"].mean()),
            "dpm_reduction_ml_pct_mean_ex_s42": float(p_ex42["dpm_reduction_ml_pct"].mean()),
            "dpm_reduction_oracle_mean": float(p_sub["dpm_reduction_oracle"].mean()),
            "dpm_reduction_oracle_pct_mean": float(p_sub["dpm_reduction_oracle_pct"].mean()),
            "ml_share_of_oracle_mean_pct": _safe_pct(
                float(p_sub["dpm_reduction_ml"].mean()), float(p_sub["dpm_reduction_oracle"].mean())
            ),
            "seeds_positive_ml": int((p_sub["dpm_reduction_ml"] > 0).sum()),
            "safe_pp_gain_ml_mean": float(p_sub["safe_pp_gain_ml"].mean()),
            "econ_reduction_ml_bvnd_mean": float(p_sub["econ_reduction_ml_bvnd"].mean()),
            "movable_saved_th2_bvnd_mean": float(p_sub["movable_saved_bvnd_th2"].mean()),
        }

    findings_path = out_tables_dir / "phase4_key_findings.json"
    findings_path.write_text(json.dumps(findings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "tables": {k: str(v) for k, v in table_paths.items()},
        "findings_json": str(findings_path),
        "figures": {k: str(v) for k, v in fig_paths.items()},
        "findings": findings,
    }


def main() -> int:
    result = run_analysis()
    print(f"Exported {len(result['tables'])} Phase 4 summary tables + JSON findings.")
    print(f"Exported {len(result['figures'])} figures (300 DPI):")
    for k, p in result["figures"].items():
        print(f"  {k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
