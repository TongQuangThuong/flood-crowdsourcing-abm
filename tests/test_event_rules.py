"""Causal checks for the boundary between the environment, dispatch and field teams."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import TEST_PREDICTIONS_BEST_PATH
from src.event_rules import FieldNeed, SiteDecision, assess_site, can_emit_at_observation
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
