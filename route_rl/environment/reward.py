from __future__ import annotations

"""Step reward calculation driven purely by configuration weights."""

from typing import Any, Dict

def compute_reward(events: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """Compute scalar step reward from step events and reward configuration.

    Formula:
        R_t = delivery * n_delivered
              - deviation_per_km * delta_km
              - late_per_min * late_minutes
              + reject * int(rejected)
              + invalid * int(invalid)

    Note: ``reject`` and ``invalid`` are configured as negative values in YAML.

    Args:
        events: Dictionary with keys ``n_delivered``, ``delta_km``,
            ``late_minutes``, ``rejected``, ``invalid``.
        cfg: Loaded RouteRL configuration dictionary.

    Returns:
        Finite scalar reward as float.
    """
    r_cfg = cfg["reward"]
    n_delivered = int(events.get("n_delivered", 0))
    delta_km = float(events.get("delta_km", 0.0))
    late_minutes = float(events.get("late_minutes", 0.0))
    rejected = bool(events.get("rejected", False))
    invalid = bool(events.get("invalid", False))

    reward = (
        float(r_cfg["delivery"]) * n_delivered
        - float(r_cfg["deviation_per_km"]) * delta_km
        - float(r_cfg["late_per_min"]) * late_minutes
        + float(r_cfg["reject"]) * int(rejected)
        + float(r_cfg["invalid"]) * int(invalid)
    )
    return float(reward)
