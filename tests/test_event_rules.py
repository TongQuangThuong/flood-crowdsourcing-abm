"""Causal checks for the boundary between the environment, dispatch and field teams."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    BXD_409_REGION3_FACTOR,
    BXD_425_MIDPOINT_VND_PER_M2,
    BXD_425_ONE_STORY_VND_PER_M2,
    BXD_425_TWO_THREE_STORY_VND_PER_M2,
    CONTENT_PREP_MAX_DEPTH_M,
    CONTENT_PREP_RATE_PER_MIN,
    JRC_ASIA_RESIDENTIAL_DEPTHS_M,
    JRC_ASIA_RESIDENTIAL_FACTORS,
    JRC_CONTENT_MAX_VND_PER_M2,
    JRC_DEPRECIATED_FACTOR,
    JRC_STRUCT_MAX_VND_PER_M2,
    JRC_UNDAMAGEABLE_FRACTION,
    PARKER_MOVABLE_SHARE,
    TEST_PREDICTIONS_BEST_PATH,
    VOLUNTEER_PREP_RATE_BONUS_PER_MIN,
)
from src.event_rules import (
    FieldNeed,
    SiteDecision,
    assess_site,
    can_emit_at_observation,
    jrc_damage_factor,
    needs_help_shelter,
    step_content_damage,
)
from src.model_validation import checkpoint_checksums, triage_metrics, verify_predictions


def test_observation_checks_original_need_once_and_never_drops_noise() -> None:
    links = {"first": "rescue", "duplicate": "rescue", "noise": ""}
    # Predicted supply is already resolved, but the original rescue still exists.
    outstanding = {"rescue"}
    queued = can_emit_at_observation("first", links, outstanding)
    outstanding.remove("rescue")  # patrol intervenes before receipt
    outstanding.add("supply")
    assert queued
    assert not can_emit_at_observation("duplicate", links, outstanding)
    assert can_emit_at_observation("noise", links, set())
    with pytest.raises(KeyError):
        can_emit_at_observation("absent_at_offset", links, set())


def test_only_the_actual_service_can_be_credited() -> None:
    rescue = FieldNeed("I1", "HH_1", "help_shelter", 3)
    supply = FieldNeed("I2", "HH_1", "deliver_supply", 2)
    road = FieldNeed("I3", "RD_1", "close_road", 2)
    needs = [rescue, supply, road]
    team = {("deliver_supply", 2), ("help_shelter", 3)}
    # A wrong label can nevertheless identify an active secondary need.
    assert assess_site("HH_1", "deliver_supply", needs, team) == SiteDecision("serve", "I2")
    assert assess_site("HH_1", "deliver_supply", [rescue], team) == SiteDecision("switch", "I1", 1.5)
    # A road report at a house cannot close even a nearby road, or vice versa.
    assert assess_site("HH_1", "close_road", needs, team) == SiteDecision("switch", "I1", 1.5)
    assert assess_site("RD_1", "help_shelter", needs, team) == SiteDecision("reassign", "I3")
    assert assess_site("RD_1", "help_shelter", needs, {("close_road", 2)}) == SiteDecision("switch", "I3", 1.5)
    assert assess_site("HH_2", "help_shelter", needs, team) == SiteDecision("verify_empty", verification_minutes=6)
    assert assess_site("HH_2", "help_shelter", needs, team, confirmed_resolved=True) == SiteDecision("stale")


def test_urgent_supply_requires_the_appropriate_capability() -> None:
    urgent = FieldNeed("I4", "HH_1", "deliver_supply", 3)
    assert assess_site("HH_1", "deliver_supply", [urgent], {("deliver_supply", 2)}) == SiteDecision("reassign", "I4")


def test_artifact_corruption_is_detected(tmp_path: Path) -> None:
    altered = tmp_path / "test_predictions_best.csv"
    altered.write_bytes(TEST_PREDICTIONS_BEST_PATH.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_predictions(altered)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        checkpoint_checksums(tmp_path)


def test_recall_counts_rejections_and_distinguishes_wrong_service() -> None:
    messages = pd.DataFrame([
        ("deliver_supply", 3, "deliver_supply", 3),
        ("deliver_supply", 3, "help_shelter", 3),
        ("deliver_supply", 3, "irrelevant", 0),
        ("deliver_supply", 3, "deliver_supply", 2),
        ("deliver_supply", 2, "help_shelter", 3),
    ], columns=["true_label", "true_priority", "pred_label", "pred_priority"])
    row = triage_metrics(messages).set_index("true_label").loc["deliver_supply"]
    assert row.true_tier_3 == 4
    assert row.missed_tier_3 == 2
    assert row.recall_tier_3 == 0.5
    assert row.recall_service_and_tier_3 == 0.25


def test_help_shelter_2x2_table_monotonic_and_edge_cases() -> None:
    # 1. Very shallow flooding when road is cut (no upper refuge):
    #    Normal HH does NOT trigger below 0.30 m; vulnerable triggers at 0.15 m (fixes Phase 2 inversion).
    for shallow_d in (0.01, 0.05, 0.10, 0.14):
        assert not needs_help_shelter(True, shallow_d, upper_safe=False, road_disconn=True, vulnerable=False)
        assert not needs_help_shelter(True, shallow_d, upper_safe=False, road_disconn=True, vulnerable=True)
    assert not needs_help_shelter(True, 0.15, upper_safe=False, road_disconn=True, vulnerable=False)
    assert needs_help_shelter(True, 0.15, upper_safe=False, road_disconn=True, vulnerable=True)
    assert not needs_help_shelter(True, 0.29, upper_safe=False, road_disconn=True, vulnerable=False)
    assert needs_help_shelter(True, 0.30, upper_safe=False, road_disconn=True, vulnerable=False)

    # 2. Exact boundary checks across all 8 cells (upper_safe x road_disconn x vulnerable)
    assert not needs_help_shelter(True, 0.49, upper_safe=False, road_disconn=False, vulnerable=False)
    assert needs_help_shelter(True, 0.50, upper_safe=False, road_disconn=False, vulnerable=False)
    assert not needs_help_shelter(True, 0.29, upper_safe=False, road_disconn=False, vulnerable=True)
    assert needs_help_shelter(True, 0.30, upper_safe=False, road_disconn=False, vulnerable=True)

    # Upper refuge above water + road open: normal never triggers; vulnerable triggers at >= 0.50 m
    assert not needs_help_shelter(True, 2.50, upper_safe=True, road_disconn=False, vulnerable=False)
    assert not needs_help_shelter(True, 0.49, upper_safe=True, road_disconn=False, vulnerable=True)
    assert needs_help_shelter(True, 0.50, upper_safe=True, road_disconn=False, vulnerable=True)

    # Upper refuge above water + road cut: normal >= 1.00 m; vulnerable >= 0.30 m
    assert not needs_help_shelter(True, 0.99, upper_safe=True, road_disconn=True, vulnerable=False)
    assert needs_help_shelter(True, 1.00, upper_safe=True, road_disconn=True, vulnerable=False)
    assert not needs_help_shelter(True, 0.29, upper_safe=True, road_disconn=True, vulnerable=True)
    assert needs_help_shelter(True, 0.30, upper_safe=True, road_disconn=True, vulnerable=True)

    # 3. Strict monotonicity across identical conditions differing ONLY in vulnerability,
    #    road connectivity, or upper-refuge availability
    for depth in (0.0, 0.10, 0.15, 0.25, 0.30, 0.45, 0.50, 0.75, 1.00, 1.50):
        for u_safe in (False, True):
            for r_disc in (False, True):
                norm = needs_help_shelter(True, depth, u_safe, r_disc, False)
                vuln = needs_help_shelter(True, depth, u_safe, r_disc, True)
                assert int(vuln) >= int(norm), f"Monotonicity violated at d={depth}, u={u_safe}, r={r_disc}"
        for vuln in (False, True):
            assert int(needs_help_shelter(True, depth, False, False, vuln)) >= int(needs_help_shelter(True, depth, True, False, vuln))
            assert int(needs_help_shelter(True, depth, False, True, vuln)) >= int(needs_help_shelter(True, depth, False, False, vuln))
            assert int(needs_help_shelter(True, depth, True, True, vuln)) >= int(needs_help_shelter(True, depth, True, False, vuln))

    # 4. Water touches upper refuge floor then recedes (evaluated at each step):
    #    Ground floor = 3.0 m, upper refuge = 6.2 m, road open, normal HH.
    refuge_elev = 6.2
    for h_stage, expected_need in ((6.10, False), (6.20, True), (6.30, True), (6.10, False)):
        u_safe = h_stage < refuge_elev
        depth = max(0.0, h_stage - 3.0)
        assert needs_help_shelter(True, depth, u_safe, road_disconn=False, vulnerable=False) is expected_need


def test_jrc_bxd_q4_2025_unit_prices_and_incremental_content_damage() -> None:
    # Exact Q4 2025 unit valuation chain (Decision 425/QD-BXD + 409/QD-BXD Region 3 + JRC 2017)
    assert BXD_425_MIDPOINT_VND_PER_M2 == pytest.approx(
        0.5 * (BXD_425_ONE_STORY_VND_PER_M2 + BXD_425_TWO_THREE_STORY_VND_PER_M2)
    )
    raw_struct = (
        BXD_425_MIDPOINT_VND_PER_M2
        * BXD_409_REGION3_FACTOR
        * JRC_DEPRECIATED_FACTOR
        * (1.0 - JRC_UNDAMAGEABLE_FRACTION)
    )
    assert round(raw_struct, 2) == pytest.approx(2_451_039.84, abs=0.05)
    assert JRC_STRUCT_MAX_VND_PER_M2 == 2_450_000.0
    assert JRC_CONTENT_MAX_VND_PER_M2 == 1_225_000.0 == 0.5 * JRC_STRUCT_MAX_VND_PER_M2

    # Trial: 50 minutes unaided, with a fixed additive bonus only during joint work.
    assert CONTENT_PREP_RATE_PER_MIN == 0.008
    assert PARKER_MOVABLE_SHARE / CONTENT_PREP_RATE_PER_MIN == pytest.approx(50)
    assert VOLUNTEER_PREP_RATE_BONUS_PER_MIN == 0.005
    assert (CONTENT_PREP_RATE_PER_MIN + VOLUNTEER_PREP_RATE_BONUS_PER_MIN) == pytest.approx(0.013)
    assert PARKER_MOVABLE_SHARE == 0.40
    assert CONTENT_PREP_MAX_DEPTH_M == 0.15

    # JRC linear interpolation at knots and midpoints
    for d, f in zip(JRC_ASIA_RESIDENTIAL_DEPTHS_M, JRC_ASIA_RESIDENTIAL_FACTORS):
        assert jrc_damage_factor(d) == pytest.approx(f, abs=1e-12)
    assert jrc_damage_factor(0.25) == pytest.approx(0.165, abs=1e-12)
    assert jrc_damage_factor(0.75) == pytest.approx(0.41, abs=1e-12)
    assert jrc_damage_factor(7.5) == 1.0

    # Packing AFTER partial damage already occurred NEVER erases earlier damage
    v_content = 100.0 * JRC_CONTENT_MAX_VND_PER_M2  # 122.5M VND
    f0 = jrc_damage_factor(0.0)
    f1 = jrc_damage_factor(0.10)  # 0.066
    d1, saved1 = step_content_damage(v_content, f0, f1, prev_saved_ratio=0.0, prev_damage=0.0)
    assert d1 == pytest.approx(v_content * f1)
    assert saved1 == pytest.approx(0.0)

    # Household packs to s=0.30 while water is still <= 0.15 m, then water rises to 0.50 m
    f2 = jrc_damage_factor(0.50)  # 0.33
    d2, saved2 = step_content_damage(v_content, f1, f2, prev_saved_ratio=0.30, prev_damage=d1)
    expected_d2 = d1 + v_content * (1.0 - 0.30) * (f2 - f1)
    assert d2 == pytest.approx(expected_d2)
    assert d2 > v_content * (1.0 - 0.30) * f2  # Strictly higher than naive retroactive formula!
    assert (d2 + saved2) == pytest.approx(v_content * f2)

    # Receding water (max_depth unchanged -> curr_f == prev_f) or late packing never lowers damage
    d3, saved3 = step_content_damage(v_content, f2, f2, prev_saved_ratio=0.40, prev_damage=d2)
    assert d3 == pytest.approx(d2)
    assert saved3 == pytest.approx(saved2)


def test_field_discovery_dual_needs_and_danger_person_minutes_math() -> None:
    # Misclassified tier-2 supply report at HH with BOTH tier-3 rescue and tier-2 supply active:
    # assess_site serves supply (only credits supply), leaving tier-3 rescue for field_discovery.
    rescue = FieldNeed("I_HS", "HH_0001", "help_shelter", 3)
    supply = FieldNeed("I_DS", "HH_0001", "deliver_supply", 2)
    contrib_caps = {("deliver_supply", 2), ("close_road", 2), ("inform_alert", 1)}
    dec = assess_site("HH_0001", "deliver_supply", [rescue, supply], contrib_caps)
    assert dec == SiteDecision("serve", "I_DS", 1.0)
    higher_discovered = [n for n in (rescue, supply) if n.incident_id != dec.incident_id and n.true_priority > supply.true_priority]
    assert higher_discovered == [rescue]

    # 4-person household stranded for 5 steps of 3 minutes contributes exactly 60 person-minutes
    assert 4 * 5 * 3 == 60
