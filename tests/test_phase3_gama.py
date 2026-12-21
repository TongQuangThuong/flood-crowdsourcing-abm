"""Phase 3 verification tests for FloodCrowdsourcing.gaml and oct2025_s42_offp00_base logs.

Covers Plan V2.1 Section 6 & PHAN_HOI_TRIEN_KHAI_PHA_3.md Section 4:
  - GAML model structure, Run_GUI (full + light), Headless_Eval, and constant parity with src/config.py
  - Five log schemas, 301 ticks and 300 exposure intervals
  - Four mutually exclusive safety states summing to 3,656 people at every tick
  - Paired baseline & structural damage equality across TH1, TH2, and Oracle
  - Monotonic cumulative damages and exact content conservation (movable_damage + movable_saved == 0.5 * struct)
  - Causal mission accounting, unique incident crediting, remote official dispatch to Contributors in TH1 & TH2,
    Oracle ground-truth labels, and TH2 online Matchmaker deduplication parity
  - Run manifest completeness
"""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from src.config import (
    BOAT_MIN_ROAD_FLOOD_DEPTH_M,
    CONTENT_PREP_MAX_DEPTH_M,
    CONTENT_PREP_RATE_PER_MIN,
    CROWD_DEDUP_RADIUS_M,
    CROWD_DEDUP_WINDOW_MIN,
    FALSE_ALARM_VERIFY_MIN,
    FIELD_BROADCAST_RADIUS_M,
    GAMA_INCLUDES_DIR,
    GIS_ROADS_PATH,
    HOUSEHOLD_LOG_COLUMNS,
    INCIDENT_LOG_COLUMNS,
    JRC_CONTENT_MAX_VND_PER_M2,
    JRC_STRUCT_MAX_VND_PER_M2,
    LOCAL_PACK_MAX_HH_SIZE,
    MISCLASSIFIED_TIME_MULTIPLIER,
    MISSIONS_COLUMNS,
    NB_HOUSEHOLDS,
    NB_OFFICIAL_BOAT_TEAMS,
    NB_SIMULATED_PEOPLE,
    NB_VULNERABLE_HOUSEHOLDS,
    PARKER_MOVABLE_SHARE,
    RUN_MANIFEST_PATH,
    SIM_LOG_ROWS,
    SIM_LOGS_DIR,
    SIM_STEP_MINUTES,
    SIM_TOTAL_MINUTES,
    SUBZONES,
    TASK_DURATION_MIN,
    TIMESERIES_COLUMNS,
    VOLUNTEER_PREP_RATE_BONUS_PER_MIN,
    ZONE_SUMMARY_COLUMNS,
)
from src.gama_model import ENTRY_POINT, model_sha256_lf, model_sources

PAIR_SCENARIO = "oct2025_s42_offp00_base"
PAIR_RUN_IDS = {
    "th1": f"{PAIR_SCENARIO}_case1_official_only",
    "th2": f"{PAIR_SCENARIO}_with_cs_ml",
    "oracle": f"{PAIR_SCENARIO}_with_cs_oracle",
}


def test_flood_crowdsourcing_gaml_structure_and_config_parity() -> None:
    sources = model_sources()
    assert set(sources) == {
        ENTRY_POINT.name, "Environment.gaml", "Household.gaml", "Rescue.gaml", "Metrics.gaml",
    }
    main = sources[ENTRY_POINT.name]
    assert "experiment Run_GUI" in main
    assert "experiment Headless_Eval" in main
    assert "reflex main_simulation_step" in main
    assert "type: java2D" in main
    assert "light_display_mode" in main
    assert "enable_crowd_channel" in main
    assert "report_links.csv" in main
    assert "contributor_counts(nb_contributors)" in main
    assert "shares_pct <- [5, 30, 50, 15]" in main
    assert "mod length(contrib_subzones)" not in main
    assert "SUBZONES <- " + str(list(SUBZONES)).replace("'", '"') in sources["Environment.gaml"]
    assert "action update_physical_flood_and_graphs" in sources["Environment.gaml"]
    assert "species rescue_center" in sources["Environment.gaml"]
    assert "bool needs_help_shelter_rule" in sources["Household.gaml"]
    assert "action evaluate_safety_status" in sources["Household.gaml"]
    assert "action arrive_and_assess_site" in sources["Rescue.gaml"]
    assert "action scan_along_traversed_segments" in sources["Rescue.gaml"]
    assert "action run_matchmaker_dispatch" in sources["Rescue.gaml"]
    assert "bool dispatch_road_closure" in sources["Rescue.gaml"]
    assert "action reconcile_confirmed_work" in sources["Rescue.gaml"]
    assert "int patrol_rank" in sources["Rescue.gaml"]
    assert "field_discovery" in sources["Rescue.gaml"]
    assert "action compute_and_record_metrics" in sources["Metrics.gaml"]
    assert "action export_all_logs" in sources["Metrics.gaml"]

    # Modes & causal boundary tokens
    text = "\n".join(sources.values())
    for mode in ("case1_official_only", "with_cs_ml", "with_cs_oracle"):
        assert mode in text

    # Key finalized constants match src/config.py
    assert f"JRC_STRUCT_MAX_VND_PER_M2 <- {JRC_STRUCT_MAX_VND_PER_M2}" in text
    assert f"JRC_CONTENT_MAX_VND_PER_M2 <- {JRC_CONTENT_MAX_VND_PER_M2}" in text
    assert f"PARKER_MOVABLE_SHARE <- {PARKER_MOVABLE_SHARE}" in text
    assert f"CONTENT_PREP_RATE_PER_MIN <- {CONTENT_PREP_RATE_PER_MIN}" in text
    assert f"LOCAL_PACK_MAX_HH_SIZE <- {LOCAL_PACK_MAX_HH_SIZE}" in text
    assert f"VOLUNTEER_PREP_BONUS_PER_MIN <- {VOLUNTEER_PREP_RATE_BONUS_PER_MIN}" in text
    assert f"CONTENT_PREP_MAX_DEPTH_M <- {CONTENT_PREP_MAX_DEPTH_M}" in text
    assert f"FALSE_ALARM_VERIFY_MIN <- {FALSE_ALARM_VERIFY_MIN}" in text
    assert f"MISCLASSIFIED_TIME_MULT <- {MISCLASSIFIED_TIME_MULTIPLIER}" in text
    assert f"DEDUP_RADIUS_M <- {CROWD_DEDUP_RADIUS_M}" in text
    assert f"DEDUP_WINDOW_MIN <- {CROWD_DEDUP_WINDOW_MIN}" in text


def test_model_hash_tracks_imports_and_ignores_line_endings(tmp_path: Path) -> None:
    entry = tmp_path / ENTRY_POINT.name
    for name, text in model_sources().items():
        (tmp_path / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    (tmp_path / "preview.gaml").write_text("model Preview", encoding="utf-8")
    expected = model_sha256_lf()
    assert model_sha256_lf(entry) == expected
    # Environment is imported indirectly, four levels below the entry point.
    leaf = tmp_path / "Environment.gaml"
    leaf.write_bytes(leaf.read_bytes() + b"\r\n// changed\r\n")
    assert model_sha256_lf(entry) != expected
    leaf.unlink()
    with pytest.raises(FileNotFoundError):
        model_sources(entry)


def test_phase3_pair_logs_schemas_conservation_and_reconciliation() -> None:
    loaded: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    for key, run_id in PAIR_RUN_IDS.items():
        run_dir = SIM_LOGS_DIR / run_id
        assert run_dir.exists(), f"Missing Phase 3 log dir: {run_dir}"
        ts = pd.read_csv(run_dir / "timeseries.csv")
        ms = pd.read_csv(run_dir / "missions.csv", keep_default_na=False)
        zs = pd.read_csv(run_dir / "zone_summary.csv")
        loaded[key] = (ts, ms, zs)

        # 1. Exact column contracts & 301 rows (cycle 0..300, minute 0..900)
        assert list(ts.columns) == TIMESERIES_COLUMNS
        assert list(ms.columns) == MISSIONS_COLUMNS
        assert list(zs.columns) == ZONE_SUMMARY_COLUMNS
        assert len(ts) == SIM_LOG_ROWS == 301
        assert ts["cycle"].tolist() == list(range(SIM_LOG_ROWS))
        assert ts["minute"].tolist() == list(range(0, SIM_TOTAL_MINUTES + 1, SIM_STEP_MINUTES))
        assert set(zs["subzone"]) == set(SUBZONES) and len(zs) == len(SUBZONES)

        # 2. Exact 300-interval danger_person_minutes accumulation (0..299; tick 300 logs only)
        assert ts["danger_person_minutes"].iloc[0] == 0.0
        dpm_diff = ts["danger_person_minutes"].diff().dropna().to_numpy()
        expected_diff = float(SIM_STEP_MINUTES) * ts["stranded_danger_people"].iloc[:-1].to_numpy()
        assert np.allclose(dpm_diff, expected_diff, atol=1e-4)

        # 3. Four mutually exclusive safety states sum to 100% (3,656 people) at every tick
        assert np.allclose(
            ts["safe_pct"],
            ts["sheltered_pct"] + ts["safe_at_home_pct"],
            atol=2e-4,
        )
        four_sum = (
            ts["sheltered_pct"]
            + ts["safe_at_home_pct"]
            + ts["pending_pct"]
            + ts["stranded_danger_pct"]
        )
        assert np.allclose(four_sum, 100.0, atol=5e-4)
        assert ((ts["stranded_danger_people"] >= 0) & (ts["stranded_danger_people"] <= NB_SIMULATED_PEOPLE)).all()

        # 4. Monotonic economic damages & exact content conservation at all 301 ticks
        assert (ts["struct_damage_bvnd"].diff().dropna() >= -1e-9).all()
        assert (ts["movable_damage_bvnd"].diff().dropna() >= -1e-9).all()
        assert np.allclose(
            ts["total_econ_damage_bvnd"],
            ts["struct_damage_bvnd"] + ts["movable_damage_bvnd"],
            atol=5e-6,
        )
        assert np.allclose(
            ts["movable_damage_bvnd"] + ts["movable_saved_bvnd"],
            0.5 * ts["struct_damage_bvnd"],
            atol=5e-6,
        )
        # No pre-05h packing credit for already-flooded houses at minute 0
        assert ts["movable_saved_bvnd"].iloc[0] == 0.0

        # 5. Exact zone_summary reconciliation with final minute 900 row of timeseries.csv
        assert int(zs["households"].sum()) == NB_HOUSEHOLDS == 1000
        assert int(zs["people"].sum()) == NB_SIMULATED_PEOPLE == 3656
        assert int(zs["vulnerable_hh_total"].sum()) == NB_VULNERABLE_HOUSEHOLDS == 15
        z_pop_sum = (
            zs["sheltered_people"]
            + zs["safe_at_home_people"]
            + zs["pending_people"]
            + zs["stranded_danger_people"]
        )
        assert (z_pop_sum == zs["people"]).all()
        assert math.isclose(
            float(zs["danger_person_minutes"].sum()),
            float(ts["danger_person_minutes"].iloc[-1]),
            abs_tol=0.1,
        )
        assert math.isclose(
            float(zs["struct_damage_bvnd"].sum()),
            float(ts["struct_damage_bvnd"].iloc[-1]),
            abs_tol=1e-4,
        )
        assert math.isclose(
            float(zs["movable_damage_bvnd"].sum()),
            float(ts["movable_damage_bvnd"].iloc[-1]),
            abs_tol=1e-4,
        )
        assert math.isclose(
            float(zs["movable_saved_bvnd"].sum()),
            float(ts["movable_saved_bvnd"].iloc[-1]),
            abs_tol=1e-4,
        )
        assert np.allclose(
            zs["initial_struct_damage_bvnd"] + zs["window_struct_damage_bvnd"],
            zs["struct_damage_bvnd"],
            atol=5e-6,
        )
        assert np.allclose(
            zs["initial_movable_damage_bvnd"] + zs["window_movable_damage_bvnd"],
            zs["movable_damage_bvnd"],
            atol=5e-6,
        )

        # 6. Mission accounting, causality & exact reconciliation with timeseries counters
        assert ms["mission_id"].is_unique
        comp = ms[ms["status"] == "completed"]
        non_comp = ms[ms["status"] != "completed"]
        assert (comp["served_service"] != "").all()
        assert (comp["served_incident_id"] != "").all()
        assert comp["served_incident_id"].is_unique  # Every incident credited at most once!
        assert (non_comp["served_service"] == "").all()
        assert (non_comp["served_incident_id"] == "").all()

        assert int(ts["services_created"].iloc[-1]) == len(ms)
        assert int(ts["services_completed"].iloc[-1]) == len(comp)
        assert int(ts["false_alarm_trips"].iloc[-1]) == int((ms["site_action"] == "verify_empty").sum())
        assert int(ts["misclassified_handled"].iloc[-1]) == int(
            ((ms["site_action"] == "switch") & (ms["status"] == "completed")).sum()
        )

        # Causal timestamps on every mission
        assert (ms["received_min"].astype(int) <= SIM_TOTAL_MINUTES).all()
        assert (ms["created_min"].astype(int) >= ms["received_min"].astype(int)).all()
        for r in ms.itertuples():
            c_min = int(r.created_min)
            assert (r.last_arrived_min == "") == (r.arrived_min == "")
            if r.dispatched_min != "":
                assert int(r.dispatched_min) >= c_min
            if r.arrived_min != "":
                assert r.dispatched_min != ""
                assert int(r.arrived_min) >= int(r.dispatched_min) + SIM_STEP_MINUTES
                assert int(r.last_arrived_min) >= int(r.arrived_min)
            if r.completed_min != "":
                assert int(r.completed_min) >= c_min
                if r.last_arrived_min != "":
                    assert int(r.completed_min) >= int(r.last_arrived_min)
                if r.site_action == "verify_empty":
                    assert int(r.completed_min) - int(r.last_arrived_min) == FALSE_ALARM_VERIFY_MIN
                    assert r.served_incident_id == ""

    # 7. Paired control invariants across TH1, TH2, and Oracle
    ts1, ms1, _ = loaded["th1"]
    ts2, ms2, _ = loaded["th2"]
    tso, mso, _ = loaded["oracle"]

    # Identical initial state at t=0 and identical structural damage across all 301 ticks!
    for col in (
        "water_level_m",
        "flooded_bld_pct",
        "awareness_pct",
        "sheltered_pct",
        "safe_at_home_pct",
        "pending_pct",
        "stranded_danger_people",
        "struct_damage_bvnd",
        "movable_damage_bvnd",
    ):
        assert ts1[col].iloc[0] == pytest.approx(ts2[col].iloc[0], abs=1e-6)
        assert ts1[col].iloc[0] == pytest.approx(tso[col].iloc[0], abs=1e-6)
    assert np.allclose(ts1["struct_damage_bvnd"], ts2["struct_damage_bvnd"], atol=1e-6)
    assert np.allclose(ts1["struct_damage_bvnd"], tso["struct_damage_bvnd"], atol=1e-6)

    # TH1: zero crowd missions AND verified remote official_bulletin dispatch to Contributors
    assert not ms1["source"].isin(["crowd_ml", "crowd_oracle"]).any()
    assert len(ms1[(ms1["source"] == "official_bulletin") & (ms1["assigned_team_type"] == "contributor")]) >= 1

    # TH2: crowd_ml active, online dedup merges ONLY reports targeting the SAME target_id
    ml_crowd = ms2[ms2["source"] == "crowd_ml"]
    assert len(ml_crowd) > 0
    assert int(ml_crowd["dedup_count"].sum()) > 0
    ml_in = pd.read_csv(GAMA_INCLUDES_DIR / PAIR_SCENARIO / "crowd_events_ml.csv").set_index("report_id")
    for r in ml_crowd.itertuples():
        rep_list = [x for x in str(r.report_ids).split(";") if x]
        assert len(rep_list) == int(r.dedup_count) + 1
        targets = set(ml_in.loc[rep_list, "target_id"].tolist())
        services = set(ml_in.loc[rep_list, "service_type"].tolist())
        assert len(targets) == 1, f"Merged reports across distinct targets: {rep_list} -> {targets}"
        assert len(services) == 1, f"Merged reports across distinct services: {rep_list} -> {services}"

    # Oracle reports always come from a real incident. A household can leave
    # after observation, so even correct reports can require an empty-site check.
    or_crowd = mso[mso["source"] == "crowd_oracle"]
    assert len(or_crowd) > 0
    base = GAMA_INCLUDES_DIR / PAIR_SCENARIO
    links = pd.read_csv(base / "report_links.csv").set_index("report_id")
    cases = pd.read_csv(base / "incidents.csv").set_index("incident_id")
    oracle = pd.read_csv(base / "crowd_events_oracle.csv").set_index("report_id")
    for r in or_crowd.itertuples():
        for report in r.report_ids.split(";"):
            actual = cases.loc[links.loc[report, "incident_id"]]
            assert actual.target_id == r.target_id
            assert actual.service_type == r.requested_service
            assert oracle.loc[report, "triage_tier"] == actual.true_priority


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_incident_stages_and_actual_packing(run_id: str) -> None:
    folder = SIM_LOGS_DIR / run_id
    inc = pd.read_csv(folder / "incident_log.csv")
    hh = pd.read_csv(folder / "household_log.csv")
    ts = pd.read_csv(folder / "timeseries.csv")
    z = pd.read_csv(folder / "zone_summary.csv").set_index("subzone")
    m = pd.read_csv(folder / "missions.csv")
    source = GAMA_INCLUDES_DIR / PAIR_SCENARIO
    potential = pd.read_csv(source / "incidents.csv")
    homes = pd.read_csv(source / "households.csv").set_index("household_id")
    assert list(inc.columns) == INCIDENT_LOG_COLUMNS
    assert list(hh.columns) == HOUSEHOLD_LOG_COLUMNS
    assert inc.incident_id.is_unique and hh.household_id.is_unique
    assert set(hh.household_id) == set(homes.index)
    assert set(inc.incident_id) == set(potential.incident_id)
    keys = ["target_id", "service_type", "true_priority", "onset_minute", "subzone"]
    pd.testing.assert_frame_equal(
        inc.set_index("incident_id")[keys].sort_index(),
        potential.set_index("incident_id")[keys].sort_index(),
    )
    stages = ["activated_min", "detected_min", "reached_min", "resolved_min"]
    for earlier, later in zip(["onset_minute", *stages], stages):
        observed = inc[later].notna()
        assert (inc.loc[observed, earlier] <= inc.loc[observed, later]).all()
        assert (inc.loc[observed, later] % SIM_STEP_MINUTES == 0).all()
        assert (inc.loc[observed, later] <= SIM_TOTAL_MINUTES).all()
    assert inc.detected_min.notna().equals(inc.detection_source.notna())
    resolved = inc.dropna(subset=["resolved_min"]).set_index("incident_id")
    served = m.dropna(subset=["served_incident_id"]).set_index("served_incident_id")
    assert set(resolved.index) == set(served.index)
    assert (served.loc[resolved.index, "completed_min"] == resolved.resolved_min).all()
    for zone, row in z.iterrows():
        part = inc[inc.subzone == zone]
        assert part.detected_min.count() == row.detected_incidents
        assert part.reached_min.count() == row.reached_incidents
        assert part.resolved_min.count() == row.completed_incidents
        for svc in ("help_shelter", "deliver_supply", "inform_alert", "close_road"):
            assert part.loc[part.service_type == svc, "activated_min"].count() == row[f"incidents_{svc}"]
    # Never accumulate two bonuses for one minute, or any during verification.
    assisted = inc[inc.assisted_packing_min > 0]
    assert assisted.service_type.eq("deliver_supply").all()
    assert assisted.true_priority.eq(2).all()
    assert assisted.reached_min.notna().all()
    assert assisted.assisted_packing_min.le(TASK_DURATION_MIN["deliver_supply"]).all()
    assert hh.assisted_packing_min.between(0, hh.packing_min).all()
    by_home = assisted.groupby("target_id").assisted_packing_min.sum()
    assert np.allclose(
        hh.household_id.map(by_home).fillna(0) + hh.local_assisted_min, hh.assisted_packing_min,
    )
    assert hh.assisted_packing_min.le(TASK_DURATION_MIN["deliver_supply"]).all()
    assert hh.saved_content_ratio.between(0, PARKER_MOVABLE_SHARE).all()
    assert np.allclose(
        hh.saved_content_ratio,
        hh.packing_min * CONTENT_PREP_RATE_PER_MIN
        + hh.assisted_packing_min * VOLUNTEER_PREP_RATE_BONUS_PER_MIN,
        atol=1e-7,
    )
    assert hh.danger_person_minutes.sum() == ts.danger_person_minutes.iloc[-1]
    for status_col, tick in [("initial_status", 0), ("final_status", -1)]:
        totals = hh.groupby(status_col).household_size.sum()
        assert totals.sum() == NB_SIMULATED_PEOPLE
        assert totals.get("stranded_danger", 0) == ts.stranded_danger_people.iloc[tick]
        for state in ("safe_at_home", "pending", "sheltered"):
            assert totals.get(state, 0) == round(ts[f"{state}_pct"].iloc[tick] * NB_SIMULATED_PEOPLE / 100)
    assert hh.loc[hh.initial_upper, "initial_status"].eq("safe_at_home").all()
    assert hh.loc[hh.final_upper, "final_status"].eq("safe_at_home").all()
    assert not (hh.away_from_home & hh.final_status.eq("safe_at_home")).any()
    always_safe = hh.initial_upper & (hh.household_id.map(homes.refuge_floor_elev_m) > ts.water_level_m.max())
    assert always_safe.any()
    assert hh.loc[always_safe, "danger_person_minutes"].eq(0).all()
    assert hh.loc[always_safe, "final_upper"].all()
    assert not inc.loc[
        inc.target_id.isin(hh.loc[always_safe, "household_id"]) & inc.service_type.eq("help_shelter"),
        "activated_min",
    ].notna().any()
    # All three lose road access while upstairs. Their floors are later overtopped.
    at_risk = hh.set_index("household_id").loc[["HH_0779", "HH_0818", "HH_0841"]]
    assert at_risk.initial_upper.all() and not at_risk.final_upper.any()
    assert ts.stranded_danger_people.iloc[0] == 252
    # Before any six-minute field warning could finish, merely passing a house
    # must not notify a dry household that missed the initial bulletin.
    dry_3 = hh.household_id.map(homes.home_wet_lvl) > ts.water_level_m.iloc[1]
    assert not (dry_3 & hh.first_aware_min.eq(SIM_STEP_MINUTES)).any()
    for tick in ts.itertuples():
        informed = hh.loc[hh.first_aware_min <= tick.minute, "household_size"].sum()
        assert tick.awareness_pct == pytest.approx(100 * informed / NB_SIMULATED_PEOPLE, abs=0.0001)


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_preparation_delay_and_local_contacts(run_id: str) -> None:
    folder = SIM_LOGS_DIR / run_id
    homes = pd.read_csv(GAMA_INCLUDES_DIR / PAIR_SCENARIO / "households.csv").set_index("household_id")
    hh = pd.read_csv(folder / "household_log.csv").set_index("household_id").reindex(homes.index)
    ts = pd.read_csv(folder / "timeseries.csv")
    missions = pd.read_csv(folder / "missions.csv").set_index("mission_id")
    # Hesitant households start their delay at first direct exposure. Other
    # households keep the original warning time even if water arrives meanwhile.
    level = ts.water_level_m.to_numpy()[None, :]
    wet = (level >= homes.home_wet_lvl.to_numpy()[:, None]) & (level > homes.home_elev_m.to_numpy()[:, None])
    first_wet = np.where(wet.any(axis=1), ts.minute.to_numpy()[wet.argmax(axis=1)], np.nan)
    trigger = hh.first_warned_min.where(homes.non_reacting.eq(0), first_wet)
    expected = np.ceil((trigger + homes.reaction_delay_min) / SIM_STEP_MINUTES) * SIM_STEP_MINUTES
    reacted = hh.reacted_min.notna()
    assert (hh.loc[reacted, "reacted_min"] == expected[reacted]).all()
    assert hh.first_packing_min.notna().equals(hh.packing_min.gt(0))
    worked = hh[hh.packing_min.gt(0)]
    assert (worked.first_packing_min >= worked.reacted_min).all()
    assert (worked.first_packing_min + worked.packing_min <= SIM_TOTAL_MINUTES).all()

    # Records of direct help belong to households, not Phase 2 incidents.
    accepted = hh[hh.local_dispatch_min.notna()]
    assert (accepted.household_size.le(LOCAL_PACK_MAX_HH_SIZE) | homes.loc[accepted.index, "vulnerable"].eq(1)).all()
    assert accepted.local_help_source.isin(["inform_alert", "patrol"]).all()
    assert (accepted.local_dispatch_min >= accepted.first_warned_min).all()
    assert accepted.local_team_id.notna().all()
    assert accepted.local_alert_mission.notna().equals(accepted.local_help_source.eq("inform_alert"))
    patrol = accepted[accepted.local_help_source.eq("patrol")]
    assert (patrol.local_dispatch_min >= patrol.reacted_min).all()
    for visit in accepted.dropna(subset=["local_alert_mission"]).itertuples():
        alert = missions.loc[visit.local_alert_mission]
        assert alert.served_service == "inform_alert" and alert.status == "completed"
        assert alert.completed_min == visit.local_dispatch_min
        assert alert.assigned_team_id == visit.local_team_id
        point = homes.loc[alert.target_id]
        home = homes.loc[visit.Index]
        assert math.hypot(point.home_x - home.home_x, point.home_y - home.home_y) <= FIELD_BROADCAST_RADIUS_M + 0.01
    arrivals = accepted.dropna(subset=["local_arrival_min"])
    assert (arrivals.local_arrival_min >= arrivals.local_dispatch_min + SIM_STEP_MINUTES).all()
    # Never grant time spent en route or waiting for the family to respond.
    assert hh.local_assisted_min.between(0, hh.assisted_packing_min).all()
    joint = hh[hh.local_assisted_min.gt(0)]
    assert not joint.empty
    assert joint.index.isin(arrivals.index).all()
    earliest = np.maximum(joint.local_arrival_min, joint.reacted_min)
    assert (joint.local_assisted_min <= joint.local_end_min.fillna(SIM_TOTAL_MINUTES) - earliest).all()
    assert (joint.local_arrival_min < pd.Series(first_wet, index=hh.index).loc[joint.index]).any()
    for _, visits in accepted.sort_values("local_dispatch_min").groupby("local_team_id"):
        assert (visits.local_dispatch_min.iloc[1:].to_numpy() >= visits.local_end_min.iloc[:-1].to_numpy()).all()


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_road_endpoints_and_confirmed_cancellations(run_id: str) -> None:
    folder = SIM_LOGS_DIR / run_id
    missions = pd.read_csv(folder / "missions.csv").set_index("mission_id")
    inc = pd.read_csv(folder / "incident_log.csv").set_index("incident_id")
    arrived_road = missions.first_arrival_site.eq("road")
    assert missions.first_road_end.notna().equals(arrived_road)
    closures = missions[arrived_road & missions.requested_service.eq("close_road")]
    assert set(closures.first_road_end) == {"u", "v"}
    assert (missions.last_observed_min >= 0).all()
    assert (missions.last_observed_min <= missions.completed_min.fillna(SIM_TOTAL_MINUTES)).all()

    # A cancellation must cite a real field completion for this target and
    # service. A switch can close the service actually performed only.
    cancelled = missions.status.eq("cancelled")
    assert cancelled.equals(missions.site_action.eq("confirmed_elsewhere"))
    assert cancelled.equals(missions.confirmed_by.notna())
    for job in missions[cancelled].itertuples():
        proof = missions.loc[job.confirmed_by]
        assert proof.status == "completed"
        assert proof.target_id == job.target_id
        assert proof.served_service == job.requested_service
        assert inc.loc[proof.served_incident_id, "true_priority"] >= job.triage_tier
        assert job.last_observed_min <= proof.completed_min <= job.completed_min
        assert job.completed_min == max(job.created_min, proof.completed_min)
        assert pd.isna(job.served_incident_id)
    # Previously cancelled jobs must not be counted as unresolved work.
    never_arrived = missions[missions.arrived_min.isna()]
    assert set(never_arrived.status) <= {"open", "assigned", "unreachable", "cancelled"}
    assert (never_arrived.status.eq("cancelled") == never_arrived.completed_min.notna()).all()


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_equal_priority_emergencies_at_one_visit_are_reported(run_id: str) -> None:
    folder = SIM_LOGS_DIR / run_id
    inc = pd.read_csv(folder / "incident_log.csv")
    missions = pd.read_csv(folder / "missions.csv")
    urgent = inc[inc.true_priority.eq(3) & inc.reached_min.notna()]
    # Both needs were verified at the same household on the same visit.
    pairs = urgent[urgent.service_type.eq("help_shelter")].merge(
        urgent[urgent.service_type.eq("deliver_supply")],
        on=["target_id", "reached_min"], suffixes=("_rescue", "_medical"),
    )
    assert not pairs.empty
    for service, need, other in (("help_shelter", "rescue", "medical"), ("deliver_supply", "medical", "rescue")):
        # A crew can switch to one urgent task on arrival (e.g. a road report
        # at a household). The second task still needs its own dispatch record.
        follow_up = pairs[pairs[f"resolved_min_{other}"].notna()]
        first_request = missions[missions.requested_service.eq(service)].groupby("target_id").created_min.min()
        switched = missions[
            missions.status.eq("completed") & missions.site_action.eq("switch")
            & missions.served_service.eq(service)
        ].set_index("served_incident_id").last_arrived_min
        requested = follow_up.target_id.map(first_request) <= follow_up.reached_min
        handled_here = follow_up[f"incident_id_{need}"].map(switched).eq(follow_up.reached_min)
        assert (requested | handled_here).all()


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_arrival_requires_the_final_street(run_id: str) -> None:
    homes = pd.read_csv(GAMA_INCLUDES_DIR / PAIR_SCENARIO / "households.csv").set_index("household_id")
    roads = gpd.read_file(GIS_ROADS_PATH).set_index("road_id")
    curve = pd.read_csv(GAMA_INCLUDES_DIR / "flood_curve_oct2025.csv").set_index("minute")
    missions = pd.read_csv(SIM_LOGS_DIR / run_id / "missions.csv")
    assert missions.arrived_min.notna().equals(missions.first_arrival_team_id.notna())
    assert missions.arrived_min.notna().equals(missions.first_arrival_site.notna())
    assert missions.loc[missions.first_arrival_site.eq("road"), "target_type"].eq("road").all()
    arrivals = missions[missions.target_type.eq("household") & missions.arrived_min.notna()]
    assert arrivals.first_arrival_site.isin(["home", "junction"]).all()
    visits = arrivals[arrivals.first_arrival_site.eq("home")]
    assert not visits.empty
    boats = {f"OFF_{i:02}" for i in range(1, NB_OFFICIAL_BOAT_TEAMS + 1)}
    for visit in visits.itertuples():
        rid = homes.loc[visit.target_id, "home_road_id"]
        road = roads.loc[rid]
        level = curve.loc[visit.arrived_min, "water_level_m"]
        if level < road.pass_lvl or (not road.is_bridge and level < road.wet_lvl):
            continue
        assert visit.first_arrival_team_id in boats, visit.mission_id
        if road.is_bridge:
            assert rid in (887, 610)
        else:
            assert level + 1e-9 >= road.pass_lvl + BOAT_MIN_ROAD_FLOOD_DEPTH_M - 0.35, visit.mission_id


def test_run_manifest_records_phase3_verification_runs() -> None:
    assert RUN_MANIFEST_PATH.exists(), f"Missing run manifest: {RUN_MANIFEST_PATH}"
    mf = pd.read_csv(RUN_MANIFEST_PATH)
    digest = model_sha256_lf()
    for run_id in [*PAIR_RUN_IDS.values(), PAIR_RUN_IDS["th2"] + "_nocrowd"]:
        assert run_id in set(mf["run_id"]), f"Missing {run_id} in {RUN_MANIFEST_PATH}"
        record = mf.set_index("run_id").loc[run_id]
        assert record.model_sha256_lf == digest
        assert record.content_prep_rate_per_min == CONTENT_PREP_RATE_PER_MIN
        assert record.enable_local_packing
        assert record.local_pack_max_hh_size == LOCAL_PACK_MAX_HH_SIZE
        ts = pd.read_csv(SIM_LOGS_DIR / run_id / "timeseries.csv")
        assert record.danger_person_minutes == ts.danger_person_minutes.iloc[-1]


def test_disabled_channel_reproduces_all_th1_logs() -> None:
    control_id = PAIR_RUN_IDS["th2"] + "_nocrowd"
    control = pd.read_csv(RUN_MANIFEST_PATH).set_index("run_id").loc[control_id]
    assert control.sim_mode == "with_cs_ml"
    assert not control.enable_crowd_channel
    for name in ("timeseries", "missions", "zone_summary", "incident_log", "household_log"):
        baseline = SIM_LOGS_DIR / PAIR_RUN_IDS["th1"] / f"{name}.csv"
        disabled = SIM_LOGS_DIR / control_id / f"{name}.csv"
        assert baseline.read_bytes() == disabled.read_bytes(), name


@pytest.mark.parametrize("run_id", PAIR_RUN_IDS.values())
def test_no_repeated_land_dispatch_for_a_confirmed_boat_case(run_id: str) -> None:
    missions = pd.read_csv(SIM_LOGS_DIR / run_id / "missions.csv")
    boats = {f"OFF_{i:02}" for i in range(1, NB_OFFICIAL_BOAT_TEAMS + 1)}
    # Look for a land team being sent back to the same household immediately
    # after it has already verified that it cannot transport the family.
    failed = missions[
        missions.status.eq("reassigned")
        & missions.requested_service.eq("help_shelter")
        & missions.assigned_team_type.eq("official")
        & ~missions.assigned_team_id.isin(boats)
    ]
    followup = missions[
        missions.source.eq("field_discovery")
        & missions.requested_service.eq("help_shelter")
        & missions.first_arrival_team_id.notna()
    ]
    for visit in failed.itertuples():
        next_attempt = followup[
            followup.target_id.eq(visit.target_id)
            & followup.created_min.eq(visit.completed_min)
        ]
        assert next_attempt.first_arrival_team_id.isin(boats).all()
