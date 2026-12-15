from __future__ import annotations
from .map_renderer import render_map
from .plotter import plot_learning_curve, plot_delivery_rate_over_training, plot_total_distance_comparison, plot_detour_distribution, plot_driver_load_heatmap

"""Automated post-training Markdown report and plot suite generator."""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))
import matplotlib
import matplotlib.pyplot as plt

def _fmt_mean_std(summary: Dict[str, Any], key: str, precision: int = 3, scale: float = 1.0) -> str:
    mean_k = f"{key}_mean"
    std_k = f"{key}_std"
    if mean_k not in summary:
        return "N/A"
    m = float(summary[mean_k]) * scale
    s = float(summary.get(std_k, 0.0)) * scale
    return f"{m:.{precision}f} ± {s:.{precision}f}"

def generate_full_report(
    run_dir: Union[str, Path],
    metrics: Dict[str, Any],
    training_logs: Sequence[Dict[str, Any]],
    baselines_metrics: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    sample_env: Optional[Any] = None,
    show_console: bool = True,
) -> Path:
    """Generate plots, Markdown report, and console summary after training/evaluation.

    Args:
        run_dir: Run output directory where ``training_report.md`` and ``report_plots/`` are saved.
        metrics: Aggregated evaluation metrics dictionary for RL (PPO).
        training_logs: Per-episode training logs collected during PPO learning.
        baselines_metrics: Optional dict with ``"B1"`` and ``"B2"`` summary dicts.
        config: Validated configuration dictionary.
        sample_env: Optional completed DeliveryEnv episode for route map rendering.
        show_console: Whether to print the numeric summary to stdout.

    Returns:
        Path to generated ``training_report.md``.
    """
    out_dir = Path(run_dir)
    plots_dir = out_dir / "report_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cfg = config or {}
    capacity_kg = float(cfg.get("drivers", {}).get("capacity_kg", 100.0))
    map_size = cfg.get("map", {}).get("size", "N/A")
    driver_count = cfg.get("drivers", {}).get("count", "N/A")
    total_timesteps = cfg.get("rl", {}).get("total_timesteps", "N/A")
    seed = cfg.get("rl", {}).get("seed", cfg.get("seed", "N/A"))
    eval_seeds = cfg.get("eval", {}).get("seeds", [])
    eval_eps = cfg.get("eval", {}).get("episodes", "N/A")

    generated_plots: Dict[str, Optional[Path]] = {
        "learning_curve": plot_learning_curve(training_logs, plots_dir / "learning_curve.png"),
        "delivery_rate": plot_delivery_rate_over_training(
            training_logs, plots_dir / "delivery_rate_training.png"
        ),
        "distance_comparison": plot_total_distance_comparison(
            metrics, baselines_metrics, plots_dir / "total_distance_comparison.png"
        ),
        "detour_distribution": plot_detour_distribution(
            metrics, baselines_metrics, plots_dir / "detour_distribution.png"
        ),
        "driver_load_heatmap": plot_driver_load_heatmap(
            metrics, capacity_kg, plots_dir / "driver_load_heatmap.png"
        ),
    }

    map_plot_path: Optional[Path] = None
    if sample_env is not None:
        fig = render_map(sample_env, mode="static")
        map_plot_path = plots_dir / "episode_map.png"
        fig.savefig(map_plot_path, bbox_inches="tight")
        plt.close(fig)
    generated_plots["episode_map"] = map_plot_path

    # Build Markdown report
    lines = [
        f"# RouteRL Training & Evaluation Report (`{out_dir.name}`)",
        "",
        "## 1. Experiment Configuration",
        f"- **Map:** `{cfg.get('map', {}).get('type', 'grid')}` `{map_size}x{map_size}`",
        f"- **Fleet:** `{driver_count}` drivers, capacity `{capacity_kg} kg`",
        f"- **Algorithm:** `{cfg.get('rl', {}).get('algorithm', 'PPO')}` (`{cfg.get('rl', {}).get('policy', 'MlpPolicy')}`)",
        f"- **Total Timesteps:** `{total_timesteps}` | **Train Seed:** `{seed}`",
        f"- **Evaluation Protocol:** `{eval_eps}` episodes x `{len(eval_seeds)}` seeds (`{eval_seeds}`)",
        "",
        "## 2. Key RL Evaluation Metrics",
        "",
        "| Metric | Value (mean ± std) |",
        "|---|---|",
        f"| `delivery_rate` | {_fmt_mean_std(metrics, 'delivery_rate', 4)} |",
        f"| `on_time_rate` | {_fmt_mean_std(metrics, 'on_time_rate', 4)} |",
        f"| `total_distance_km` | {_fmt_mean_std(metrics, 'total_distance_km', 2)} km |",
        f"| `mean_detour_km_per_order` | {_fmt_mean_std(metrics, 'mean_detour_km_per_order', 3)} km |",
        f"| `detour_ratio` | {_fmt_mean_std(metrics, 'detour_ratio', 3)} |",
        f"| `mean_driver_load_kg` | {_fmt_mean_std(metrics, 'mean_driver_load_kg', 2)} kg |",
        f"| `invalid_actions` | {_fmt_mean_std(metrics, 'invalid_actions', 2)} |",
        f"| `episode_duration_min` (sim time) | {_fmt_mean_std(metrics, 'episode_duration_min', 1)} min |",
        f"| `episode_wall_time_sec` (CPU time) | {_fmt_mean_std(metrics, 'episode_wall_time_sec', 4)} s |",
        f"| `episode_reward` | {_fmt_mean_std(metrics, 'episode_reward', 2)} |",
        "",
    ]

    if baselines_metrics and ("B1" in baselines_metrics or "B2" in baselines_metrics):
        b1 = baselines_metrics.get("B1", {})
        b2 = baselines_metrics.get("B2", {})
        lines.extend(
            [
                "## 3. Comparison Against Baselines (B1 & B2)",
                "",
                "| Metric | RL (PPO) | B1 (Nearest) | B2 (Min Insertion) |",
                "|---|---|---|---|",
            ]
        )
        comp_rows = [
            ("delivery_rate", 4, ""),
            ("on_time_rate", 4, ""),
            ("total_distance_km", 2, " km"),
            ("mean_detour_km_per_order", 3, " km"),
            ("detour_ratio", 3, ""),
            ("mean_driver_load_kg", 2, " kg"),
            ("invalid_actions", 2, ""),
            ("episode_duration_min", 1, " min"),
            ("episode_reward", 2, ""),
        ]
        for key, prec, unit in comp_rows:
            rl_str = f"{_fmt_mean_std(metrics, key, prec)}{unit}"
            b1_str = f"{_fmt_mean_std(b1, key, prec)}{unit}" if b1 else "N/A"
            b2_str = f"{_fmt_mean_std(b2, key, prec)}{unit}" if b2 else "N/A"
            lines.append(f"| `{key}` | {rl_str} | {b1_str} | {b2_str} |")

        rl_dr = float(metrics.get("delivery_rate_mean", 0.0))
        if rl_dr < 0.95:
            lines.extend(
                [
                    "",
                    f"> **Note:** RL `delivery_rate` is `{rl_dr:.3f}` (< 0.95 target threshold). "
                    "Distance comparison should be interpreted alongside delivery completion.",
                ]
            )
        lines.append("")

    lines.extend(["## 4. Visual Reports", ""])
    plot_titles = {
        "learning_curve": "Learning Curve (Reward / Episode)",
        "delivery_rate": "Delivery Rate Over Training",
        "distance_comparison": "Total Distance Comparison (RL vs B1 vs B2)",
        "detour_distribution": "Distribution of Insertion Detours",
        "driver_load_heatmap": "Driver Load Heatmap (kg)",
        "episode_map": "Typical Evaluation Episode Routes",
    }
    for key, title in plot_titles.items():
        p = generated_plots.get(key)
        if p is not None and p.exists():
            lines.append(f"### {title}")
            lines.append(f"![{title}](report_plots/{p.name})")
            lines.append("")

    report_path = out_dir / "training_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    if show_console:
        print("\n" + "=" * 68)
        print(f"RouteRL Training Report saved to: {report_path}")
        print("=" * 68)
        print(f"  delivery_rate            : {_fmt_mean_std(metrics, 'delivery_rate', 4)}")
        print(f"  on_time_rate             : {_fmt_mean_std(metrics, 'on_time_rate', 4)}")
        print(f"  total_distance_km        : {_fmt_mean_std(metrics, 'total_distance_km', 2)} km")
        print(f"  mean_detour_km_per_order : {_fmt_mean_std(metrics, 'mean_detour_km_per_order', 3)} km")
        print(f"  mean_driver_load_kg      : {_fmt_mean_std(metrics, 'mean_driver_load_kg', 2)} kg")
        print(f"  invalid_actions          : {_fmt_mean_std(metrics, 'invalid_actions', 2)}")
        print(f"  episode_duration_min     : {_fmt_mean_std(metrics, 'episode_duration_min', 1)} min")
        if baselines_metrics:
            for bname in ("B1", "B2"):
                if bname in baselines_metrics:
                    bm = baselines_metrics[bname]
                    print(
                        f"  [{bname}] dist={_fmt_mean_std(bm, 'total_distance_km', 2)} km | "
                        f"DR={_fmt_mean_std(bm, 'delivery_rate', 4)} | "
                        f"OT={_fmt_mean_std(bm, 'on_time_rate', 4)}"
                    )
        print(f"  Plots saved in           : {plots_dir}")
        print("=" * 68 + "\n")

    return report_path
