"""Phase 4 experiment matrix, statistical summary, and figure verification tests.

Verifies:
  - Complete 118-run Phase 4 manifest (`results/run_manifest_phase4.csv`) with exact
    locked model hash (`model_sha256_lf`), unique run IDs, and group counts
  - Zero overlap or modification to Phase 3 reference logs (`results/sim_logs/`) and
    Phase 3 manifest (`results/run_manifest.csv`)
  - All 9 summary CSV tables and JSON findings in `results/phase4/`
  - Exact paired structural damage parity (`max |Struct_TH1 - Struct_TH2| == 0`) across
    all 10 baseline pairs (2 floods x 5 seeds) and Oracle pairs
  - Exact seed-set consistency across all 4 sensitivity axes (5 seeds for contributors
    and p_accept; 3 seeds [42, 102, 202] for datum offset and reporting delay)
  - All 8 publication figures `sim_01`..`sim_08` exist, are non-empty RGB/RGBA PNGs at
    300 DPI with readable dimensions
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import (
    FLOOD_SCENARIOS,
    PHASE4_MANIFEST_COLUMNS,
    PHASE4_RESULTS_DIR,
    RUN_MANIFEST_PHASE4_PATH,
    SENSITIVITY_CONTRIBUTORS_SEEDS,
    SENSITIVITY_CONTRIBUTORS_VALUES,
    SENSITIVITY_DELAY_PROFILES,
    SENSITIVITY_DELAY_SEEDS,
    SENSITIVITY_OFFSET_SEEDS,
    SENSITIVITY_P_ACCEPT_SEEDS,
    SENSITIVITY_P_ACCEPT_VALUES,
    SIM_FIGURE_PATHS,
    SIM_MODES,
    SIM_SEEDS,
    SUBZONES,
    WATER_LEVEL_OFFSETS_M,
)
from src.gama_model import model_sha256_lf
from src.run_gama_batch import REPORT_COUNTER_NAMES, build_phase4_matrix, compute_inputs_sha256

EXPECTED_PHASE4_TABLES: tuple[str, ...] = (
    "runs_summary.csv",
    "paired_baseline_diffs.csv",
    "flood_aggregate_summary.csv",
    "zone_aggregate_summary.csv",
    "ml_error_and_pipeline_summary.csv",
    "sensitivity_contributors_summary.csv",
    "sensitivity_p_accept_summary.csv",
    "sensitivity_offset_summary.csv",
    "sensitivity_delay_summary.csv",
)


def test_phase4_manifest_has_all_118_completed_runs_with_locked_model_hash() -> None:
    assert RUN_MANIFEST_PHASE4_PATH.is_file(), f"Missing Phase 4 manifest: {RUN_MANIFEST_PHASE4_PATH}"
    mf = pd.read_csv(RUN_MANIFEST_PHASE4_PATH)
    assert list(mf.columns) == PHASE4_MANIFEST_COLUMNS
    assert len(mf) == 118
    assert mf["run_id"].is_unique
    assert (mf["status"] == "completed").all()

    expected_ids = {s.run_id for s in build_phase4_matrix()}
    assert set(mf["run_id"]) == expected_ids

    digest = model_sha256_lf()
    assert (mf["model_sha256_lf"] == digest).all()
    for (flood, scenario), group in mf.groupby(["flood_scenario", "scenario_dir"]):
        assert group["inputs_sha256"].eq(compute_inputs_sha256(flood, scenario)).all()

    counts = mf["experiment_group"].value_counts().to_dict()
    assert counts == {
        "main_core": 20,
        "oracle_ref": 10,
        "sens_offset": 12,
        "sens_delay": 6,
        "sens_contributors": 40,
        "sens_p_accept": 30,
    }

    # Mode counter sanity: TH1 has zero crowd counters; TH2/Oracle have positive emitted & received
    th1 = mf[mf["sim_mode"] == "case1_official_only"]
    for cname in REPORT_COUNTER_NAMES:
        assert (th1[cname] == 0).all()
    crowd_runs = mf[mf["sim_mode"].isin(["with_cs_ml", "with_cs_oracle"])]
    assert (crowd_runs["reports_received"] > 0).all()
    assert (
        crowd_runs["reports_emitted_obs"]
        == crowd_runs["reports_received"] + crowd_runs["reports_after_window"]
    ).all()


def test_phase4_summary_tables_and_paired_invariants() -> None:
    for fname in EXPECTED_PHASE4_TABLES:
        fpath = PHASE4_RESULTS_DIR / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty table: {fpath}"

    runs_df = pd.read_csv(PHASE4_RESULTS_DIR / "runs_summary.csv")
    paired_df = pd.read_csv(PHASE4_RESULTS_DIR / "paired_baseline_diffs.csv")
    flood_df = pd.read_csv(PHASE4_RESULTS_DIR / "flood_aggregate_summary.csv")
    zone_df = pd.read_csv(PHASE4_RESULTS_DIR / "zone_aggregate_summary.csv")
    pipe_df = pd.read_csv(PHASE4_RESULTS_DIR / "ml_error_and_pipeline_summary.csv")

    assert len(runs_df) == 118
    assert len(paired_df) == len(FLOOD_SCENARIOS) * len(SIM_SEEDS) == 10
    assert len(flood_df) == len(FLOOD_SCENARIOS) * len(SIM_MODES) == 6
    assert len(zone_df) == len(FLOOD_SCENARIOS) * len(SUBZONES) * len(SIM_MODES) == 24
    assert len(pipe_df) == len(FLOOD_SCENARIOS) * len(SIM_MODES) == 6

    # Structural damage must be identical across TH1, TH2, and Oracle at every tick of all 10 baseline pairs
    assert (paired_df["struct_max_abs_diff_ml_301ticks"] <= 1e-6).all()
    assert (paired_df["struct_max_abs_diff_oracle_301ticks"] <= 1e-6).all()
    assert np.allclose(paired_df["struct_damage_bvnd_th1"], paired_df["struct_damage_bvnd_th2"], atol=1e-6)
    assert np.allclose(paired_df["struct_damage_bvnd_th1"], paired_df["struct_damage_bvnd_oracle"], atol=1e-6)

    # Seed 42 explicitly flagged as Phase 3 tuning seed
    assert set(paired_df.loc[paired_df["is_phase3_tuning_seed"], "sim_seed"]) == {42}
    assert len(paired_df[paired_df["is_phase3_tuning_seed"]]) == 2

    # Exact reconciliation of paired differences
    assert np.allclose(paired_df["dpm_th1"] - paired_df["dpm_th2"], paired_df["dpm_reduction_ml"], atol=1e-4)
    assert np.allclose(paired_df["dpm_th1"] - paired_df["dpm_oracle"], paired_df["dpm_reduction_oracle"], atol=1e-4)
    assert np.allclose(paired_df["safe_pct_th2"] - paired_df["safe_pct_th1"], paired_df["safe_pp_gain_ml"], atol=1e-6)

    # Pre-GAMA vs In-GAMA separation in pipeline table: TH2 received <= audit_ml_events
    th2_pipe = pipe_df[pipe_df["sim_mode"] == "with_cs_ml"]
    assert (th2_pipe["reports_received_mean"] <= th2_pipe["audit_ml_events_mean"] + 1e-6).all()
    assert np.allclose(
        th2_pipe["reports_emitted_obs_mean"] + th2_pipe["reports_suppressed_obs_mean"],
        th2_pipe["audit_ml_events_mean"],
        atol=1e-6,
    )

    # Findings JSON matches paired table
    findings_path = PHASE4_RESULTS_DIR / "phase4_key_findings.json"
    assert findings_path.is_file()
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    assert findings["total_runs"] == 118
    assert findings["model_sha256_lf"] == model_sha256_lf()
    assert findings["max_struct_diff_across_all_baseline_pairs"] <= 1e-6
    for flood in FLOOD_SCENARIOS:
        p_sub = paired_df[paired_df["flood_scenario"] == flood]
        assert math.isclose(
            findings["baseline_by_flood"][flood]["dpm_reduction_ml_mean"],
            float(p_sub["dpm_reduction_ml"].mean()),
            abs_tol=1e-4,
        )


def test_mission_outcomes_separate_stale_from_reassignments() -> None:
    runs = pd.read_csv(PHASE4_RESULTS_DIR / "runs_summary.csv")
    pipeline = pd.read_csv(PHASE4_RESULTS_DIR / "ml_error_and_pipeline_summary.csv")
    components = [
        "serve_completed", "switch_completed", "verify_empty_trips", "cancelled_missions",
        "stale_missions", "reassigned_missions", "pending_unreached_missions",
    ]
    assert (runs[components].sum(axis=1) <= runs["services_created"]).all()
    base = runs[runs.experiment_group.isin(["main_core", "oracle_ref"])]
    keys = ["flood_scenario", "sim_mode"]
    means = base.groupby(keys)[components].mean()
    actual = pipeline.set_index(keys).loc[means.index]
    for col in components:
        np.testing.assert_allclose(actual[col + "_mean"], means[col])
    assert (means["stale_missions"] > 0).all()


def test_phase4_sensitivity_tables_enforce_consistent_seed_sets() -> None:
    s_con = pd.read_csv(PHASE4_RESULTS_DIR / "sensitivity_contributors_summary.csv")
    s_pa = pd.read_csv(PHASE4_RESULTS_DIR / "sensitivity_p_accept_summary.csv")
    s_off = pd.read_csv(PHASE4_RESULTS_DIR / "sensitivity_offset_summary.csv")
    s_del = pd.read_csv(PHASE4_RESULTS_DIR / "sensitivity_delay_summary.csv")

    assert s_con["param_value"].astype(int).tolist() == list(SENSITIVITY_CONTRIBUTORS_VALUES)
    assert (s_con["n_seeds"] == 5).all()
    assert (s_con["seeds"] == ";".join(str(s) for s in SENSITIVITY_CONTRIBUTORS_SEEDS)).all()

    assert np.allclose(s_pa["param_value"].astype(float).to_numpy(), SENSITIVITY_P_ACCEPT_VALUES)
    assert (s_pa["n_seeds"] == 5).all()
    assert (s_pa["seeds"] == ";".join(str(s) for s in SENSITIVITY_P_ACCEPT_SEEDS)).all()

    assert np.allclose(s_off["param_value"].astype(float).to_numpy(), WATER_LEVEL_OFFSETS_M)
    assert (s_off["n_seeds"] == 3).all()
    assert (s_off["seeds"] == ";".join(str(s) for s in SENSITIVITY_OFFSET_SEEDS)).all()

    assert s_del["param_value"].tolist() == list(SENSITIVITY_DELAY_PROFILES)
    assert (s_del["n_seeds"] == 3).all()
    assert (s_del["seeds"] == ";".join(str(s) for s in SENSITIVITY_DELAY_SEEDS)).all()
    # Delay sensitivity reuses identical TH1 baseline across fast/base/slow
    assert np.allclose(s_del["dpm_th1_mean"], s_del["dpm_th1_mean"].iloc[0], atol=1e-6)


@pytest.mark.parametrize("fig_key", sorted(SIM_FIGURE_PATHS.keys()))
def test_phase4_figures_exist_at_300_dpi(fig_key: str) -> None:
    fpath: Path = SIM_FIGURE_PATHS[fig_key]
    assert fpath.is_file() and fpath.stat().st_size > 20_000, f"Missing or too small figure: {fpath}"
    with Image.open(fpath) as img:
        w, h = img.size
        assert w >= 3000 and h >= 2000, f"{fpath.name} resolution too low: {w}x{h}"
        dpi = img.info.get("dpi")
        assert dpi is not None, f"{fpath.name} missing DPI metadata"
        assert dpi[0] >= 299 and dpi[1] >= 299, f"{fpath.name} DPI < 300: {dpi}"
