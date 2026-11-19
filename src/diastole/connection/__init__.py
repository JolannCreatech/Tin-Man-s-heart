"""External heart-rate connections for DIASTOLE.

``simulated`` is the default source; ``garmin`` reads a BLE heart-rate strap
through :class:`~diastole.connection.garmin.GarminHeartRateSensor`.
"""

from __future__ import annotations

from diastole.sensors.base import HeartRateSensor
from diastole.sensors.simulated import SimulatedHeartRateSensor

from .garmin import DEFAULT_GARMIN_ADDRESS, GarminHeartRateSensor, parse_heart_rate

CONNECTIONS = ("simulated", "garmin")

__all__ = [
    "CONNECTIONS",
    "DEFAULT_GARMIN_ADDRESS",
    "GarminHeartRateSensor",
    "create_connection",
    "parse_heart_rate",
]


def create_connection(
    name: str,
    *,
    scenario: str = "rest",
    seed: int = 0,
    address: str | None = None,
    timeout: float = 10.0,
) -> HeartRateSensor:
    """Build a heart-rate source.  The caller owns its start/stop lifecycle."""

    if name == "simulated":
        return SimulatedHeartRateSensor(scenario=scenario, seed=seed)
    if name == "garmin":
        return GarminHeartRateSensor(
            address=address or DEFAULT_GARMIN_ADDRESS, timeout=timeout
        )
    raise ValueError(f"Unknown connection {name!r}; expected one of {CONNECTIONS}")
