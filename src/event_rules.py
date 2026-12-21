"""Reference rules for the environment and field teams, independent of dispatch.

Pass only the outstanding needs at the stated instant. Never pass the entire
incident timeline, a future depth, a classifier error flag or an audit row.
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from src.config import (
    FALSE_ALARM_VERIFY_MIN,
    INCIDENT_HELP_SHELTER_NO_REFUGE_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M,
    INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_UPPER_CUT_DEPTH_M,
    INCIDENT_HELP_SHELTER_VULN_UPPER_OPEN_DEPTH_M,
    JRC_ASIA_RESIDENTIAL_DEPTHS_M,
    JRC_ASIA_RESIDENTIAL_FACTORS,
    MISCLASSIFIED_TIME_MULTIPLIER,
)


def can_emit_at_observation(
    report_id: str,
    report_links: Mapping[str, str],
    outstanding_ids: Collection[str],
) -> bool:
    """Environment only. At observation, test the original need even for a wrong prediction.

    The empty key denotes noise. A missing report is a data error, never noise.
    Queue an accepted report until receipt without consulting this gate again.
    """
    incident_id = report_links[report_id]
    return incident_id == "" or incident_id in outstanding_ids


@dataclass(frozen=True)
class FieldNeed:
    incident_id: str
    target_id: str
    service_type: str
    true_priority: int


@dataclass(frozen=True)
class SiteDecision:
    action: str
    incident_id: str | None = None
    handling_multiplier: float = 1.0
    verification_minutes: float = 0.0


def assess_site(
    target_id: str,
    requested_service: str,
    outstanding: Iterable[FieldNeed],
    capabilities: Collection[tuple[str, int]],
    *,
    confirmed_resolved: bool = False,
) -> SiteDecision:
    """Pick one actual need on arrival. Only completed service earns credit.

    Capabilities are (service, tier) pairs for this team at this location.
    Confirmed resolution requires evidence available on site or via an update.
    """
    local = [need for need in outstanding if need.target_id == target_id]
    if not local:
        if confirmed_resolved:
            return SiteDecision("stale")
        return SiteDecision("verify_empty", verification_minutes=FALSE_ALARM_VERIFY_MIN)

    # A different task cannot silently replace an outstanding request that needs
    # a more qualified team. No access to the report's reference label.
    task = min(
        local,
        key=lambda n: (n.service_type != requested_service, -n.true_priority, n.incident_id),
    )
    if (task.service_type, task.true_priority) not in capabilities:
        return SiteDecision("reassign", task.incident_id)
    if task.service_type != requested_service:
        return SiteDecision("switch", task.incident_id, MISCLASSIFIED_TIME_MULTIPLIER)
    return SiteDecision("serve", task.incident_id)


def needs_help_shelter(
    cell_wet: bool,
    depth_m: float,
    upper_safe: bool,
    road_disconn: bool,
    vulnerable: bool,
) -> bool:
    """Monotonic 2x2 physical help_shelter threshold rule shared with GAMA & Phase 2 generator.

    Thresholds apply to indoor ground-floor depth when river-connected water has reached the cell.
    When water reaches or exceeds refuge_floor_elev_m, upper_safe must be False.
    """
    if not cell_wet:
        return False
    if not upper_safe:
        if not road_disconn:
            thresh = (
                INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_OPEN_DEPTH_M
                if vulnerable
                else INCIDENT_HELP_SHELTER_NO_REFUGE_OPEN_DEPTH_M
            )
            return depth_m >= thresh
        thresh = (
            INCIDENT_HELP_SHELTER_VULN_NO_REFUGE_CUT_DEPTH_M
            if vulnerable
            else INCIDENT_HELP_SHELTER_NO_REFUGE_CUT_DEPTH_M
        )
        return depth_m >= thresh
    if not road_disconn:
        return vulnerable and (depth_m >= INCIDENT_HELP_SHELTER_VULN_UPPER_OPEN_DEPTH_M)
    thresh = (
        INCIDENT_HELP_SHELTER_VULN_UPPER_CUT_DEPTH_M
        if vulnerable
        else INCIDENT_HELP_SHELTER_UPPER_CUT_DEPTH_M
    )
    return depth_m >= thresh


def jrc_damage_factor(depth_m: float) -> float:
    """Piecewise-linear interpolation on JRC 2017 Asia Residential curve (Table 3-2)."""
    if depth_m <= JRC_ASIA_RESIDENTIAL_DEPTHS_M[0]:
        return float(JRC_ASIA_RESIDENTIAL_FACTORS[0])
    if depth_m >= JRC_ASIA_RESIDENTIAL_DEPTHS_M[-1]:
        return float(JRC_ASIA_RESIDENTIAL_FACTORS[-1])
    for i in range(len(JRC_ASIA_RESIDENTIAL_DEPTHS_M) - 1):
        d0 = JRC_ASIA_RESIDENTIAL_DEPTHS_M[i]
        d1 = JRC_ASIA_RESIDENTIAL_DEPTHS_M[i + 1]
        if d0 <= depth_m <= d1:
            f0 = JRC_ASIA_RESIDENTIAL_FACTORS[i]
            f1 = JRC_ASIA_RESIDENTIAL_FACTORS[i + 1]
            return float(f0 + (f1 - f0) * (depth_m - d0) / (d1 - d0))
    return float(JRC_ASIA_RESIDENTIAL_FACTORS[-1])


def step_content_damage(
    v_content: float,
    prev_f: float,
    curr_f: float,
    prev_saved_ratio: float,
    prev_damage: float,
) -> tuple[float, float]:
    """Incremental irreversible content damage rule (Phase 3).

    Packing after damage already occurred only protects the remaining undamaged increment
    max(0, F(t) - F(t-1)); receding water never reduces cumulative damage.
    Returns (curr_damage, curr_saved_vs_no_packing).
    """
    df = max(0.0, curr_f - prev_f)
    curr_damage = prev_damage + v_content * (1.0 - prev_saved_ratio) * df
    curr_saved = v_content * curr_f - curr_damage
    return curr_damage, curr_saved
