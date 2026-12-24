"""Unit & integration tests for the Phase 4 GAMA Headless batch runner (src/run_gama_batch.py).

These tests verify the 118-run matrix design, Phase 3 isolation guards, input checksums
for all 22 locked scenarios, Headless XML generation & parsing, exact 5-counter
reconstruction (including crowd reports merged into non-crowd missions), counter
mismatch fail-fast behavior, and strict --resume invalidation without launching GAMA.
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    PHASE4_MANIFEST_COLUMNS,
    RUN_MANIFEST_PATH,
    SENSITIVITY_CONTRIBUTORS_SEEDS,
    SENSITIVITY_DELAY_SEEDS,
    SENSITIVITY_OFFSET_SEEDS,
    SENSITIVITY_P_ACCEPT_SEEDS,
    SIM_LOG_FILENAMES,
    SIM_LOGS_DIR,
    SIM_SEEDS,
    phase4_run_id,
)
from src.gama_model import model_sha256_lf
from src.run_gama_batch import (
    REPORT_COUNTER_NAMES,
    _guard_phase3_isolation,
    build_headless_xml,
    build_manifest_row,
    build_phase4_matrix,
    can_resume_run,
    compute_inputs_sha256,
    load_manifest,
    parse_headless_xml_outputs,
    reconstruct_report_counters,
    run_batch,
    select_specs,
    upsert_manifest_row,
    validate_run_outputs,
    verify_group_reconciliation,
    verify_trial_against_phase3,
)


def test_phase4_matrix_structure_counts_and_seed_consistency() -> None:
    matrix = build_phase4_matrix()
    assert len(matrix) == 118
    assert len({s.run_id for s in matrix}) == 118

    by_group: dict[str, list] = {}
    for spec in matrix:
        by_group.setdefault(spec.experiment_group, []).append(spec)

    assert len(by_group["main_core"]) == 20
    assert len(by_group["oracle_ref"]) == 10
    assert len(by_group["sens_offset"]) == 12
    assert len(by_group["sens_delay"]) == 6
    assert len(by_group["sens_contributors"]) == 40
    assert len(by_group["sens_p_accept"]) == 30

    assert len(select_specs("trial")) == 2
    assert len(select_specs("baseline")) == 30
    assert len(select_specs("sensitivity")) == 88
    assert len(select_specs("all")) == 118

    # Seed sets locked per sensitivity axis (Method B)
    assert sorted({s.sim_seed for s in by_group["sens_offset"]}) == sorted(SENSITIVITY_OFFSET_SEEDS) == [42, 102, 202]
    assert sorted({s.sim_seed for s in by_group["sens_delay"]}) == sorted(SENSITIVITY_DELAY_SEEDS) == [42, 102, 202]
    assert sorted({s.sim_seed for s in by_group["sens_contributors"]}) == sorted(SENSITIVITY_CONTRIBUTORS_SEEDS) == sorted(SIM_SEEDS)
    assert sorted({s.sim_seed for s in by_group["sens_p_accept"]}) == sorted(SENSITIVITY_P_ACCEPT_SEEDS) == sorted(SIM_SEEDS)

    # Delay sensitivity only runs TH2 (TH1 reuses base)
    assert {s.sim_mode for s in by_group["sens_delay"]} == {"with_cs_ml"}

    # Trial pair uses the exact canonical run_ids from main_core so results are reused automatically
    trial_ids = [s.run_id for s in select_specs("trial")]
    main_ids = {s.run_id for s in by_group["main_core"]}
    assert set(trial_ids) <= main_ids
    assert trial_ids == [
        "oct2025_s42_offp00_base_case1_official_only_c060_p080",
        "oct2025_s42_offp00_base_with_cs_ml_c060_p080",
    ]


def test_all_22_scenario_inputs_exist_and_hash_deterministically() -> None:
    matrix = build_phase4_matrix()
    unique_inputs = sorted({(s.flood_scenario, s.scenario_dir) for s in matrix})
    assert len(unique_inputs) == 22
    hashes = {
        key: compute_inputs_sha256(key[0], key[1])
        for key in unique_inputs
    }
    assert all(len(h) == 64 for h in hashes.values())
    assert len(set(hashes.values())) == 22
    # Deterministic on repeat lookup
    for key, expected in hashes.items():
        assert compute_inputs_sha256(key[0], key[1]) == expected


def test_phase3_isolation_guard_blocks_overwrites(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Phase 3 directory"):
        _guard_phase3_isolation(SIM_LOGS_DIR, tmp_path / "manifest.csv")
    with pytest.raises(ValueError, match="Phase 3 directory"):
        _guard_phase3_isolation(SIM_LOGS_DIR / "nested", tmp_path / "manifest.csv")
    with pytest.raises(ValueError, match="Phase 3 manifest"):
        _guard_phase3_isolation(tmp_path / "logs", RUN_MANIFEST_PATH)
    # Safe Phase 4 paths pass
    _guard_phase3_isolation(tmp_path / "sim_logs_phase4", tmp_path / "run_manifest_phase4.csv")


def test_headless_xml_builder_and_parser(tmp_path: Path) -> None:
    spec = select_specs("trial")[1]  # with_cs_ml
    xml_str = build_headless_xml(spec, output_dir_gama="../../results/sim_logs_phase4/" + spec.run_id)
    root = ET.fromstring(xml_str)
    sim = root.find("Simulation")
    assert sim is not None
    assert sim.attrib["experiment"] == "Headless_Eval"
    params = {p.attrib["name"]: (p.attrib["type"], p.attrib["value"]) for p in sim.findall("Parameters/Parameter")}
    assert params["sim_mode"] == ("STRING", "with_cs_ml")
    assert params["nb_contributors"] == ("INT", "60")
    assert params["p_accept_service"] == ("FLOAT", "0.8000")
    assert params["run_id"] == ("STRING", spec.run_id)
    assert params["output_dir"][1].startswith("../../results/sim_logs_phase4/")

    outputs = [o.attrib["name"] for o in sim.findall("Outputs/Output")]
    assert outputs == ["cycle_done", "danger_person_minutes", "total_econ_damage_bvnd", "wall_elapsed_s"]

    # Optional observer mode includes the 5 report counters in Outputs
    xml_with_cnt = build_headless_xml(
        spec,
        output_dir_gama="../../results/sim_logs_phase4/" + spec.run_id,
        include_global_counters=True,
    )
    outputs_ext = [o.attrib["name"] for o in ET.fromstring(xml_with_cnt).findall(".//Outputs/Output")]
    for cname in REPORT_COUNTER_NAMES:
        assert cname in outputs_ext

    # Simulate GAMA simulation-outputs1.xml with 2 steps (step 0 and step 300)
    out_xml = tmp_path / "simulation-outputs1.xml"
    out_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<Simulation id="1">
  <Step id="0">
    <Variable name="cycle_done" value="0"/>
    <Variable name="reports_emitted_obs" value="1"/>
    <Variable name="reports_suppressed_obs" value="0"/>
    <Variable name="reports_received" value="0"/>
    <Variable name="reports_after_window" value="0"/>
    <Variable name="reports_dedup_merged" value="0"/>
  </Step>
  <Step id="300">
    <Variable name="cycle_done" value="300"/>
    <Variable name="danger_person_minutes" value="545304.0"/>
    <Variable name="total_econ_damage_bvnd" value="379.116727"/>
    <Variable name="wall_elapsed_s" value="127.45"/>
    <Variable name="reports_emitted_obs" value="163"/>
    <Variable name="reports_suppressed_obs" value="29"/>
    <Variable name="reports_received" value="163"/>
    <Variable name="reports_after_window" value="0"/>
    <Variable name="reports_dedup_merged" value="21"/>
  </Step>
</Simulation>
""",
        encoding="utf-8",
    )
    parsed = parse_headless_xml_outputs(tmp_path)
    assert parsed["xml_found"]
    assert parsed["monitors"]["cycle_done"] == 300
    assert parsed["monitors"]["wall_elapsed_s"] == pytest.approx(127.45)
    assert parsed["report_counters"] == {
        "reports_emitted_obs": 163,
        "reports_suppressed_obs": 29,
        "reports_received": 163,
        "reports_after_window": 0,
        "reports_dedup_merged": 21,
    }


def test_validate_and_counter_reconstruction_on_phase3_logs() -> None:
    # Validate TH1, TH2, and Oracle directly against the locked Phase 3 verification logs
    th1_spec, th2_spec = select_specs("trial")
    oracle_spec = [
        s for s in select_specs("oracle_ref")
        if s.flood_scenario == "oct2025" and s.sim_seed == 42
    ][0]

    th1_dir = SIM_LOGS_DIR / "oct2025_s42_offp00_base_case1_official_only"
    th2_dir = SIM_LOGS_DIR / "oct2025_s42_offp00_base_with_cs_ml"
    or_dir = SIM_LOGS_DIR / "oct2025_s42_offp00_base_with_cs_oracle"

    v1 = validate_run_outputs(th1_spec, th1_dir)
    assert v1["reports_received"] == 0
    assert v1["reports_emitted_obs"] == 0
    assert v1["reports_dedup_merged"] == 0

    v2 = validate_run_outputs(th2_spec, th2_dir)
    assert v2["reports_emitted_obs"] + v2["reports_suppressed_obs"] == 192
    assert v2["reports_received"] == v2["reports_emitted_obs"]  # 0 after-window on s42
    assert v2["reports_merged_into_non_crowd"] > 0  # Verified crowd reports merged into patrol/official missions
    assert v2["counters_source"] == "csv_reconstructed"

    # Matching XML counters pass with gama_xml_verified
    exact_xml = {k: v2[k] for k in REPORT_COUNTER_NAMES}
    v2_xml = validate_run_outputs(th2_spec, th2_dir, xml_counters=exact_xml)
    assert v2_xml["counters_source"] == "gama_xml_verified"

    # Any counter mismatch between XML and CSV MUST fail loudly
    bad_xml = dict(exact_xml)
    bad_xml["reports_dedup_merged"] += 1
    with pytest.raises(ValueError, match="MISMATCH between GAMA XML counters"):
        validate_run_outputs(th2_spec, th2_dir, xml_counters=bad_xml)

    vo = validate_run_outputs(oracle_spec, or_dir)
    assert vo["reports_emitted_obs"] + vo["reports_suppressed_obs"] == 174
    assert vo["reports_merged_into_non_crowd"] > 0


def test_strict_resume_checks_hashes_config_and_live_outputs(tmp_path: Path) -> None:
    logs_root = tmp_path / "sim_logs_phase4"
    manifest_path = tmp_path / "run_manifest_phase4.csv"

    th1_spec, th2_spec = select_specs("trial")
    model_hash = model_sha256_lf()

    for spec, p3_suffix in (
        (th1_spec, "case1_official_only"),
        (th2_spec, "with_cs_ml"),
    ):
        src_dir = SIM_LOGS_DIR / f"oct2025_s42_offp00_base_{p3_suffix}"
        dst_dir = spec.output_dir_path(logs_root)
        shutil.copytree(src_dir, dst_dir)
        in_hash = compute_inputs_sha256(spec.flood_scenario, spec.scenario_dir)
        validated = validate_run_outputs(spec, dst_dir)
        row = build_manifest_row(
            spec=spec,
            validated=validated,
            wall_elapsed_s=127.5,
            model_hash=model_hash,
            inputs_hash=in_hash,
            memory="4096m",
            workers=1,
            logs_root=logs_root,
        )
        upsert_manifest_row(row, manifest_path=manifest_path)

    mf = load_manifest(manifest_path)
    assert list(mf.columns) == PHASE4_MANIFEST_COLUMNS
    assert len(mf) == 2

    # 1. Valid cache passes strict resume
    in_hash_s42 = compute_inputs_sha256("oct2025", "oct2025_s42_offp00_base")
    ok, reason = can_resume_run(th2_spec, mf, model_hash, in_hash_s42, logs_root=logs_root)
    assert ok and reason == "valid_cached"

    # 2. Group reconciliation & 10-CSV Phase 3 comparison pass (including LF vs CRLF normalization)
    rec = verify_group_reconciliation("trial", mf, logs_root=logs_root)
    assert rec["pairs_checked"] == 1
    # Convert Phase 4 copy to pure LF (matching GAMA save output on Windows) while Phase 3 checkout may be CRLF
    for fname in SIM_LOG_FILENAMES:
        p = th2_spec.output_dir_path(logs_root) / fname
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    p3_cmp = verify_trial_against_phase3(logs_root=logs_root)
    assert all(info["all_lf_equal"] for info in p3_cmp.values())
    assert sum(len(info["files"]) for info in p3_cmp.values()) == 10

    # 3. Model hash mismatch invalidates resume
    ok, reason = can_resume_run(th2_spec, mf, "0" * 64, in_hash_s42, logs_root=logs_root)
    assert not ok and reason == "model_sha256_mismatch"

    # 4. Inputs hash mismatch invalidates resume
    ok, reason = can_resume_run(th2_spec, mf, model_hash, "1" * 64, logs_root=logs_root)
    assert not ok and reason == "inputs_sha256_mismatch"

    # 5. Config change in manifest invalidates resume
    mf_bad_cfg = mf.copy()
    mf_bad_cfg.loc[mf_bad_cfg["run_id"] == th2_spec.run_id, "nb_contributors"] = 100
    ok, reason = can_resume_run(th2_spec, mf_bad_cfg, model_hash, in_hash_s42, logs_root=logs_root)
    assert not ok and reason == "config_mismatch:nb_contributors"

    mf_bad_metric = mf.copy()
    mf_bad_metric.loc[mf_bad_metric["run_id"] == th2_spec.run_id, "pending_unreached_missions"] += 1
    ok, reason = can_resume_run(th2_spec, mf_bad_metric, model_hash, in_hash_s42, logs_root=logs_root)
    assert not ok and reason == "manifest_metric_mismatch:pending_unreached_missions"

    # 6. Missing or corrupted output CSV invalidates resume
    (th2_spec.output_dir_path(logs_root) / "household_log.csv").unlink()
    ok, reason = can_resume_run(th2_spec, mf, model_hash, in_hash_s42, logs_root=logs_root)
    assert not ok and reason.startswith("output_validation_failed:")


def test_resume_preserves_incompatible_completed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    spec = select_specs("trial")[0]
    out = spec.output_dir_path(tmp_path / "logs")
    out.mkdir(parents=True)
    saved = out / "timeseries.csv"
    saved.write_bytes(b"keep")
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([{"run_id": spec.run_id, "status": "completed", "model_sha256_lf": "old"}]).to_csv(
        manifest, index=False
    )
    monkeypatch.setattr("src.run_gama_batch._setup_logger", lambda _: logging.getLogger(__name__))
    monkeypatch.setattr("src.run_gama_batch.execute_single_run", lambda *a, **k: pytest.fail("Unexpected launch"))
    with pytest.raises(FileExistsError, match="model_sha256_mismatch"):
        run_batch(run_ids=[spec.run_id], logs_root=tmp_path / "logs", manifest_path=manifest, resume=True)
    assert saved.read_bytes() == b"keep"


def test_phase4_run_id_format_cases() -> None:
    assert phase4_run_id("oct2025", 42, "case1_official_only") == "oct2025_s42_offp00_base_case1_official_only_c060_p080"
    assert phase4_run_id("oct2025", 42, "with_cs_ml", offset_m=-0.30) == "oct2025_s42_offm30_base_with_cs_ml_c060_p080"
    assert phase4_run_id("oct2025", 102, "with_cs_ml", delay_profile="slow") == "oct2025_s102_offp00_slow_with_cs_ml_c060_p080"
    assert phase4_run_id("oct2025", 42, "with_cs_ml", nb_contributors=0, p_accept_service=1.0) == "oct2025_s42_offp00_base_with_cs_ml_c000_p100"
    assert phase4_run_id("oct2025", 42, "with_cs_ml", enable_crowd_channel=False) == "oct2025_s42_offp00_base_with_cs_ml_nocrowd_c060_p080"
    assert len(SIM_LOG_FILENAMES) == 5
