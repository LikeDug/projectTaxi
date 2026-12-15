"""Evaluate a saved RouteRL model, optionally comparing greedy baselines."""

import argparse
from pathlib import Path

from route_rl.agents.ppo_agent import evaluate_ppo_model
from route_rl.utils.config import apply_cli_overrides, load_config
from route_rl.utils.metrics import save_metrics_csv, save_metrics_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--map-size", type=int)
    parser.add_argument("--drivers", type=int)
    parser.add_argument("--capacity", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    cfg = apply_cli_overrides(
        load_config(args.config),
        map_size=args.map_size,
        drivers=args.drivers,
        capacity=args.capacity,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
    )
    bundle = evaluate_ppo_model(args.model, cfg, run_baselines=not args.no_baselines)
    out_dir = Path(args.model).resolve().parent
    save_metrics_csv(bundle["rl_records"], out_dir / "eval_episodes.csv")
    save_metrics_json(bundle["rl_summary"], out_dir / "eval_summary.json")
    if bundle["baselines_records"]:
        save_metrics_csv(bundle["baselines_records"], out_dir / "baselines_episodes.csv")
        save_metrics_json(bundle["baselines_summary"], out_dir / "baselines_summary.json")
    print(f"RL delivery rate: {bundle['rl_summary']['delivery_rate_mean']:.4f}")
    for name, summary in bundle["baselines_summary"].items():
        print(f"{name} delivery rate: {summary['delivery_rate_mean']:.4f}")
    print(f"Metrics saved to: {out_dir}")


if __name__ == "__main__":
    main()
