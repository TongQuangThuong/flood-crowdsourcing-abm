"""Reference rules for the environment and field teams, independent of dispatch.

Pass only the outstanding needs at the stated instant. Never pass the entire
incident timeline, a future depth, a classifier error flag or an audit row.
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from src.config import FALSE_ALARM_VERIFY_MIN, MISCLASSIFIED_TIME_MULTIPLIER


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
