from __future__ import annotations

"""Configuration loading, validation, and CLI override helpers."""

import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "map": {
        "type": "grid",
        "size": 100,
    },
    "drivers": {
        "count": 90,
        "capacity_kg": 100.0,
        "speed_kmh": 30.0,
    },
    "episode": {
        "orders_min": 60,
        "orders_max": 120,
        "default": 90,
        "max_steps": None,
    },
    "orders": {
        "weight_min_kg": 8.0,
        "weight_max_kg": 35.0,
    },
    "time": {
        "tick_seconds": 60,
        "ready_window": [0, 80],
        "due_window": [310, 930],
    },
    "road": {
        "congestion_factor": 1.0,
        "dynamic": False,
        "edge_length_km": 1.0,
    },
    "reward": {
        "delivery": 12.0,
        "deviation_per_km": 0.12,
        "late_per_min": 0.25,
        "reject": -6.0,
        "invalid": -25.0,
    },
    "rl": {
        "algorithm": "PPO",
        "total_timesteps": 150000,
        "seed": 42,
        "policy": "MlpPolicy",
        "learning_rate": 3.0e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "gamma": 0.99,
        "ent_coef": 0.01,
    },
    "eval": {
        "episodes": 15,
        "seeds": [42, 43, 44, 45, 46],
    },
    "paths": {
        "runs_dir": "runs/experiments",
    },
}

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate configuration parameters and enforce invariants.

    Args:
        cfg: Parsed configuration dictionary.

    Returns:
        Validated configuration dictionary.

    Raises:
        ValueError: If any parameter violates system constraints.
    """
    seed = int(cfg.get("seed", 42))
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    map_cfg = cfg.get("map", {})
    map_size = int(map_cfg.get("size", 9))
    if map_size < 5:
        raise ValueError(f"map.size must be >= 5, got {map_size}")
    if map_cfg.get("type", "grid") != "grid":
        raise ValueError(f"Unsupported map.type: {map_cfg.get('type')}. Expected 'grid'.")

    drv_cfg = cfg.get("drivers", {})
    driver_count = int(drv_cfg.get("count", 8))
    if driver_count < 1:
        raise ValueError(f"drivers.count must be >= 1, got {driver_count}")
    capacity_kg = float(drv_cfg.get("capacity_kg", 100.0))
    if capacity_kg <= 0.0:
        raise ValueError(f"drivers.capacity_kg must be > 0, got {capacity_kg}")
    speed_kmh = float(drv_cfg.get("speed_kmh", 30.0))
    if speed_kmh <= 0.0:
        raise ValueError(f"drivers.speed_kmh must be > 0, got {speed_kmh}")

    ep_cfg = cfg.get("episode", {})
    orders_min = int(ep_cfg.get("orders_min", 60))
    orders_max = int(ep_cfg.get("orders_max", 120))
    orders_default = int(ep_cfg.get("default", 90))
    if orders_min < 1 or orders_max < orders_min:
        raise ValueError(
            f"Invalid episode order bounds: orders_min={orders_min}, orders_max={orders_max}"
        )
    if not (orders_min <= orders_default <= orders_max):
        raise ValueError(
            f"episode.default ({orders_default}) must lie in [{orders_min}, {orders_max}]"
        )

    ord_cfg = cfg.get("orders", {})
    w_min = float(ord_cfg.get("weight_min_kg", 8.0))
    w_max = float(ord_cfg.get("weight_max_kg", 35.0))
    if w_min <= 0.0 or w_max < w_min:
        raise ValueError(f"Invalid order weight range: [{w_min}, {w_max}]")

    time_cfg = cfg.get("time", {})
    tick_seconds = float(time_cfg.get("tick_seconds", 60))
    if tick_seconds <= 0.0:
        raise ValueError(f"time.tick_seconds must be > 0, got {tick_seconds}")

    ready_w = time_cfg.get("ready_window", [0, 80])
    due_w = time_cfg.get("due_window", [25, 75])
    if len(ready_w) != 2 or ready_w[0] < 0 or ready_w[1] < ready_w[0]:
        raise ValueError(f"Invalid time.ready_window: {ready_w}")
    if len(due_w) != 2 or due_w[0] <= 0 or due_w[1] < due_w[0]:
        raise ValueError(f"Invalid time.due_window: {due_w}")

    road_cfg = cfg.get("road", {})
    congestion = float(road_cfg.get("congestion_factor", 1.0))
    if congestion < 1.0 and not bool(road_cfg.get("dynamic", False)):
        raise ValueError(f"road.congestion_factor must be >= 1.0 in static mode, got {congestion}")
    edge_len = float(road_cfg.get("edge_length_km", 1.0))
    if edge_len <= 0.0:
        raise ValueError(f"road.edge_length_km must be > 0, got {edge_len}")

    rl_cfg = cfg.get("rl", {})
    if int(rl_cfg.get("seed", seed)) < 0:
        raise ValueError("rl.seed must be >= 0")
    if int(rl_cfg.get("total_timesteps", 150000)) < 1:
        raise ValueError("rl.total_timesteps must be >= 1")

    eval_cfg = cfg.get("eval", {})
    if int(eval_cfg.get("episodes", 15)) < 1:
        raise ValueError("eval.episodes must be >= 1")
    if not eval_cfg.get("seeds"):
        raise ValueError("eval.seeds must be a non-empty list")

    return cfg

def load_config(config_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load configuration from a YAML file path or dictionary and validate it.

    Args:
        config_or_path: Path to YAML config file or an already-parsed dict.

    Returns:
        Validated configuration dictionary merged with defaults.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: If configuration values are invalid.
    """
    if isinstance(config_or_path, dict):
        merged = _deep_merge(DEFAULT_CONFIG, config_or_path)
        return validate_config(merged)

    path = Path(config_or_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping.")

    merged = _deep_merge(DEFAULT_CONFIG, raw)
    return validate_config(merged)

def save_config(cfg: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Save configuration dictionary as a YAML file.

    Args:
        cfg: Configuration dictionary.
        path: Output YAML path.

    Returns:
        Path to saved file.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return out

def apply_cli_overrides(
    cfg: Dict[str, Any],
    *,
    map_size: Optional[int] = None,
    drivers: Optional[int] = None,
    capacity: Optional[float] = None,
    seed: Optional[int] = None,
    timesteps: Optional[int] = None,
    eval_episodes: Optional[int] = None,
    runs_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply optional CLI overrides on top of a loaded configuration.

    Args:
        cfg: Base configuration dictionary.
        map_size: Override for ``map.size``.
        drivers: Override for ``drivers.count``.
        capacity: Override for ``drivers.capacity_kg``.
        seed: Override for ``seed`` and ``rl.seed``.
        timesteps: Override for ``rl.total_timesteps``.
        eval_episodes: Override for ``eval.episodes``.
        runs_dir: Override for ``paths.runs_dir``.

    Returns:
        Updated and validated configuration dictionary.
    """
    updated = copy.deepcopy(cfg)
    if map_size is not None:
        updated["map"]["size"] = int(map_size)
    if drivers is not None:
        updated["drivers"]["count"] = int(drivers)
    if capacity is not None:
        updated["drivers"]["capacity_kg"] = float(capacity)
    if seed is not None:
        updated["seed"] = int(seed)
        updated["rl"]["seed"] = int(seed)
    if timesteps is not None:
        updated["rl"]["total_timesteps"] = int(timesteps)
    if eval_episodes is not None:
        updated["eval"]["episodes"] = int(eval_episodes)
    if runs_dir is not None:
        updated.setdefault("paths", {})["runs_dir"] = str(runs_dir)
    return validate_config(updated)
