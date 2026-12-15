"""Train RouteRL, evaluate it against baselines, and generate a report."""

import argparse

from route_rl.agents.ppo_agent import train
from route_rl.utils.config import apply_cli_overrides, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--map-size", type=int)
    parser.add_argument("--drivers", type=int)
    parser.add_argument("--capacity", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--runs-dir")
    parser.add_argument("--no-baselines", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(
        load_config(args.config),
        map_size=args.map_size,
        drivers=args.drivers,
        capacity=args.capacity,
        seed=args.seed,
        timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        runs_dir=args.runs_dir,
    )
    model_path, metrics = train(cfg, run_baselines=not args.no_baselines)
    print(f"Model: {model_path}")
    print(f"Delivery rate: {metrics['delivery_rate_mean']:.4f}")


if __name__ == "__main__":
    main()
