from __future__ import annotations

from ..environment.delivery_env import DeliveryEnv
from ..agents.baseline_nearest import select_driver_nearest
from ..agents.baseline_insertion import select_driver_min_insertion
from ..utils.config import load_config, save_config
from ..utils.metrics import aggregate_episode_metrics, save_metrics_csv, save_metrics_json
from ..visualization.training_report import generate_full_report

"""PPO training, evaluation, and automated experiment logging for RouteRL."""

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

class _SeededTrainWrapper(gym.Wrapper):
    """Supplies sequential disjoint episode seeds on each reset during PPO training."""

    def __init__(self, env: DeliveryEnv, base_seed: int) -> None:
        super().__init__(env)
        self.base_seed = int(base_seed)
        self._ep_counter = 0

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            ep_seed = int(seed)
        else:
            # Offset by 100_000 so training episodes stay disjoint from eval seeds.
            ep_seed = self.base_seed + 100000 + self._ep_counter
            self._ep_counter += 1
        return self.env.reset(seed=ep_seed, options=options)

class TrainingMetricsCallback(BaseCallback):
    """SB3 callback collecting per-episode KPIs throughout training."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.episode_logs: List[Dict[str, Any]] = []
        self._episode_num = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if done and "episode_metrics" in info:
                self._episode_num += 1
                ep_metrics = dict(info["episode_metrics"])
                ep_metrics["episode"] = self._episode_num
                ep_metrics["timesteps"] = int(self.num_timesteps)
                self.episode_logs.append(ep_metrics)
        return True

def evaluate_policy(
    cfg: Dict[str, Any],
    action_fn: Callable[[DeliveryEnv, np.ndarray], int],
    *,
    seeds: Optional[List[int]] = None,
    episodes_per_seed: Optional[int] = None,
    strategy_name: str = "Policy",
    capture_sample_env: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[DeliveryEnv]]:
    """Run deterministic multi-seed evaluation on identical episode sequences.

    Args:
        cfg: Validated configuration dictionary.
        action_fn: Callable ``(env, obs) -> action_int``.
        seeds: List of evaluation seeds (defaults to ``cfg["eval"]["seeds"]``).
        episodes_per_seed: Episodes per seed (defaults to ``cfg["eval"]["episodes"]``).
        strategy_name: Label stored in each episode record.
        capture_sample_env: If True, returns the first completed DeliveryEnv for map plotting.

    Returns:
        Tuple of (episode_records, aggregated_summary, sample_env).
    """
    eval_seeds = [int(s) for s in (seeds or cfg["eval"]["seeds"])]
    n_eps = int(episodes_per_seed or cfg["eval"]["episodes"])

    records: List[Dict[str, Any]] = []
    detours_all: List[float] = []
    sample_env: Optional[DeliveryEnv] = None

    for base_seed in eval_seeds:
        for ep_idx in range(n_eps):
            env = DeliveryEnv(cfg)
            ep_seed = base_seed * 1000 + ep_idx
            obs, _ = env.reset(seed=ep_seed)
            done = False
            while not done:
                action = int(action_fn(env, obs))
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            ep_metrics = dict(info.get("episode_metrics") or env.get_episode_metrics())
            ep_metrics["strategy"] = strategy_name
            ep_metrics["eval_seed"] = base_seed
            ep_metrics["episode_idx"] = ep_idx
            ep_metrics["episode_seed"] = ep_seed
            records.append(ep_metrics)
            detours_all.extend(env.detours_km)

            if capture_sample_env and sample_env is None:
                sample_env = env

    summary = aggregate_episode_metrics(records)
    summary["strategy"] = strategy_name
    summary["detours_km_all"] = [float(x) for x in detours_all]
    return records, summary, sample_env

def evaluate_ppo_model(
    model_path: Union[str, Path],
    cfg: Dict[str, Any],
    *,
    run_baselines: bool = True,
) -> Dict[str, Any]:
    """Load a saved PPO model and evaluate it (optionally alongside B1 and B2)."""
    model = MaskablePPO.load(str(model_path))

    def ppo_action(_env: DeliveryEnv, obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True, action_masks=_env.action_masks())
        return int(action)

    rl_records, rl_summary, sample_env = evaluate_policy(
        cfg,
        ppo_action,
        strategy_name="RL_PPO",
        capture_sample_env=True,
    )

    baselines: Dict[str, Any] = {}
    baseline_records: List[Dict[str, Any]] = []
    if run_baselines:
        b1_records, b1_summary, _ = evaluate_policy(
            cfg,
            lambda env, _obs: select_driver_nearest(env, env.current_order),
            strategy_name="B1_Nearest",
        )
        b2_records, b2_summary, _ = evaluate_policy(
            cfg,
            lambda env, _obs: select_driver_min_insertion(env, env.current_order),
            strategy_name="B2_MinInsertion",
        )
        baselines["B1"] = b1_summary
        baselines["B2"] = b2_summary
        baseline_records.extend(b1_records)
        baseline_records.extend(b2_records)

    return {
        "rl_records": rl_records,
        "rl_summary": rl_summary,
        "baselines_summary": baselines,
        "baselines_records": baseline_records,
        "sample_env": sample_env,
    }

def train(
    config_or_path: Union[str, Path, Dict[str, Any]],
    *,
    run_dir: Optional[Union[str, Path]] = None,
    run_baselines: bool = True,
    generate_report: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Train a PPO agent on DeliveryEnv, evaluate, export metrics, and generate report.

    Args:
        config_or_path: Path to YAML configuration or configuration dict.
        run_dir: Optional explicit output directory for model, metrics, and report.
        run_baselines: Whether to evaluate B1 and B2 on the same eval seeds.
        generate_report: Whether to invoke ``generate_full_report`` automatically.

    Returns:
        Tuple of ``(model_path_str, eval_summary_dict)``.
    """
    cfg = load_config(config_or_path)
    rl_cfg = cfg["rl"]
    rl_seed = int(rl_cfg.get("seed", cfg.get("seed", 42)))

    if run_dir is None:
        runs_root = Path(cfg.get("paths", {}).get("runs_dir", "runs"))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = runs_root / f"{timestamp}_seed{rl_seed}"
    else:
        out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    def make_env() -> gym.Env:
        base_env = DeliveryEnv(cfg)
        return _SeededTrainWrapper(base_env, base_seed=rl_seed)

    vec_env = DummyVecEnv([make_env])
    model = MaskablePPO(
        policy=str(rl_cfg.get("policy", "MlpPolicy")),
        env=vec_env,
        learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
        n_steps=int(rl_cfg.get("n_steps", 2048)),
        batch_size=int(rl_cfg.get("batch_size", 64)),
        gamma=float(rl_cfg.get("gamma", 0.99)),
        ent_coef=float(rl_cfg.get("ent_coef", 0.01)),
        seed=rl_seed,
        verbose=0,
    )

    callback = TrainingMetricsCallback()
    total_timesteps = int(rl_cfg.get("total_timesteps", 150000))
    model.learn(total_timesteps=total_timesteps, callback=callback)

    model_path = out_dir / "model.zip"
    model.save(str(model_path))
    vec_env.close()

    # Save training logs
    save_metrics_csv(callback.episode_logs, out_dir / "training_logs.csv")
    save_metrics_json(callback.episode_logs, out_dir / "training_logs.json")

    # Deterministic evaluation + B1/B2 comparison
    eval_bundle = evaluate_ppo_model(model_path, cfg, run_baselines=run_baselines)
    rl_records = eval_bundle["rl_records"]
    rl_summary = eval_bundle["rl_summary"]
    baselines_summary = eval_bundle["baselines_summary"]
    baselines_records = eval_bundle["baselines_records"]
    sample_env = eval_bundle["sample_env"]

    save_metrics_csv(rl_records, out_dir / "eval_episodes.csv")
    save_metrics_json(rl_summary, out_dir / "eval_summary.json")
    if baselines_records:
        save_metrics_csv(baselines_records, out_dir / "baselines_episodes.csv")
        save_metrics_json(baselines_summary, out_dir / "baselines_summary.json")

    if generate_report:

        generate_full_report(
            run_dir=out_dir,
            metrics=rl_summary,
            training_logs=callback.episode_logs,
            baselines_metrics=baselines_summary if baselines_summary else None,
            config=cfg,
            sample_env=sample_env,
        )

    return str(model_path), rl_summary
