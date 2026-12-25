"""Explicit training job lifecycle state machine."""
from __future__ import annotations

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "CREATED": frozenset({"QUEUED", "CANCELLED"}),
    "QUEUED": frozenset({"STARTING", "CANCELLED"}),
    "STARTING": frozenset({"RUNNING", "STOPPING", "FAILED", "INTERRUPTED"}),
    "RUNNING": frozenset({"STOPPING", "COMPLETED", "FAILED", "INTERRUPTED"}),
    "STOPPING": frozenset({"STOPPED", "COMPLETED", "FAILED", "INTERRUPTED"}),
    "STOPPED": frozenset({"QUEUED", "STARTING"}),
    "INTERRUPTED": frozenset({"QUEUED", "STARTING"}),
    "COMPLETED": frozenset(),
    "FAILED": frozenset({"QUEUED"}),
    "CANCELLED": frozenset(),
}

TERMINAL_STATES = frozenset({"COMPLETED", "CANCELLED"})
ACTIVE_STATES = frozenset({"STARTING", "RUNNING", "STOPPING"})


def can_transition(current: str, target: str) -> bool:
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def validate_transition(current: str, target: str) -> None:
    if not can_transition(current, target):
        raise ValueError(f"Invalid training job transition: {current} -> {target}")
