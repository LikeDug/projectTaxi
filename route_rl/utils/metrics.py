from __future__ import annotations
from ..simulator.driver_manager import Driver
from ..simulator.order_generator import Order, OrderStatus

"""Episode and aggregate metric calculation plus CSV/JSON export helpers."""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd

def compute_episode_metrics(
    *,
    orders: Sequence[Order],
    spawned_count: int,
    drivers: Sequence[Driver],
    detours_km: Sequence[float],
    load_samples_kg: Sequence[np.ndarray],
    invalid_actions: int,
    episode_steps: int,
    episode_duration_min: float,
    episode_wall_time_sec: float,
    episode_reward: float,
) -> Dict[str, Any]:
    """Compute standardized per-episode KPI metrics."""
    delivered_on_time = sum(1 for o in orders if o.status == OrderStatus.DELIVERED)
    delivered_late = sum(1 for o in orders if o.status == OrderStatus.LATE)
    delivered_total = delivered_on_time + delivered_late
    rejected_total = sum(1 for o in orders if o.status == OrderStatus.REJECTED)

    spawned = max(1, int(spawned_count))
    delivery_rate = float(delivered_total / spawned)
    on_time_rate = float(delivered_on_time / delivered_total) if delivered_total > 0 else 0.0

    total_distance_km = float(sum(d.total_distance_km for d in drivers))
    mean_detour_km_per_order = float(np.mean(detours_km)) if detours_km else 0.0

    direct_sum_km = float(
        sum(
            o.direct_distance_km
            for o in orders
            if o.status in (OrderStatus.DELIVERED, OrderStatus.LATE)
        )
    )
    detour_ratio = float(total_distance_km / direct_sum_km) if direct_sum_km > 0 else 0.0

    if load_samples_kg:
        load_matrix = np.vstack(load_samples_kg)  # shape: (ticks, n_drivers)
        mean_driver_load_kg = float(np.mean(load_matrix))
        per_driver_mean_load_kg = [float(x) for x in np.mean(load_matrix, axis=0)]
    else:
        mean_driver_load_kg = 0.0
        per_driver_mean_load_kg = [0.0 for _ in drivers]

    return {
        "spawned_orders": int(spawned_count),
        "delivered_orders": int(delivered_total),
        "on_time_orders": int(delivered_on_time),
        "late_orders": int(delivered_late),
        "rejected_orders": int(rejected_total),
        "delivery_rate": delivery_rate,
        "on_time_rate": on_time_rate,
        "total_distance_km": total_distance_km,
        "mean_detour_km_per_order": mean_detour_km_per_order,
        "detour_ratio": detour_ratio,
        "mean_driver_load_kg": mean_driver_load_kg,
        "per_driver_mean_load_kg": per_driver_mean_load_kg,
        "invalid_actions": int(invalid_actions),
        "episodes_steps": int(episode_steps),
        "episode_duration_min": float(episode_duration_min),
        "episode_wall_time_sec": float(episode_wall_time_sec),
        "episode_reward": float(episode_reward),
    }

AGGREGATE_NUMERIC_KEYS = [
    "delivery_rate",
    "on_time_rate",
    "total_distance_km",
    "mean_detour_km_per_order",
    "detour_ratio",
    "mean_driver_load_kg",
    "invalid_actions",
    "episodes_steps",
    "episode_duration_min",
    "episode_wall_time_sec",
    "episode_reward",
]

def aggregate_episode_metrics(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean and std across a list of episode metric dicts."""
    if not episodes:
        return {}

    summary: Dict[str, Any] = {"num_episodes": len(episodes)}
    for key in AGGREGATE_NUMERIC_KEYS:
        vals = [float(ep[key]) for ep in episodes if key in ep]
        if vals:
            summary[f"{key}_mean"] = float(np.mean(vals))
            summary[f"{key}_std"] = float(np.std(vals, ddof=0))

    # Aggregate per-driver load profiles for heatmap reporting.
    driver_profiles = [
        ep["per_driver_mean_load_kg"]
        for ep in episodes
        if "per_driver_mean_load_kg" in ep and ep["per_driver_mean_load_kg"]
    ]
    if driver_profiles:
        summary["per_driver_load_matrix_kg"] = driver_profiles
        summary["per_driver_mean_load_kg"] = [
            float(x) for x in np.mean(np.array(driver_profiles, dtype=float), axis=0)
        ]
    return summary

def save_metrics_csv(records: Sequence[Dict[str, Any]], path: Union[str, Path]) -> Path:
    """Save scalar episode records to CSV (excluding nested list fields)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    for row in records:
        cleaned.append(
            {
                k: v
                for k, v in row.items()
                if not isinstance(v, (list, dict, np.ndarray))
            }
        )
    df = pd.DataFrame(cleaned)
    df.to_csv(out, index=False)
    return out

def save_metrics_json(data: Any, path: Union[str, Path]) -> Path:
    """Save metrics dictionary or list to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return out
