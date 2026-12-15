from __future__ import annotations

"""Matplotlib plotting utilities for RouteRL training and evaluation reports."""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_learning_curve(
    training_logs: Sequence[Dict[str, Any]],
    out_path: Union[str, Path],
) -> Optional[Path]:
    """Plot episode reward over training timesteps/episodes with rolling mean."""
    if not training_logs:
        return None
    df = pd.DataFrame(training_logs)
    x = df["timesteps"] if "timesteps" in df.columns else np.arange(1, len(df) + 1)
    y = df["episode_reward"] if "episode_reward" in df.columns else df.get("reward")
    if y is None:
        return None

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=140)
    ax.plot(x, y, color="#93C5FD", alpha=0.45, linewidth=1.0, label="Episode Reward")
    window = max(3, min(20, len(y) // 5 or 1))
    rolling = pd.Series(y).rolling(window=window, min_periods=1).mean()
    ax.plot(x, rolling, color="#1D4ED8", linewidth=2.2, label=f"Rolling Mean (w={window})")

    ax.set_xlabel("Training Timesteps" if "timesteps" in df.columns else "Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("PPO Learning Curve (Episode Reward)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_delivery_rate_over_training(
    training_logs: Sequence[Dict[str, Any]],
    out_path: Union[str, Path],
) -> Optional[Path]:
    """Plot delivery rate trajectory during training."""
    if not training_logs:
        return None
    df = pd.DataFrame(training_logs)
    if "delivery_rate" not in df.columns:
        return None

    x = df["timesteps"] if "timesteps" in df.columns else np.arange(1, len(df) + 1)
    y = df["delivery_rate"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=140)
    ax.plot(x, y, color="#6EE7B7", alpha=0.45, linewidth=1.0, label="Episode Delivery Rate")
    window = max(3, min(20, len(y) // 5 or 1))
    rolling = pd.Series(y).rolling(window=window, min_periods=1).mean()
    ax.plot(x, rolling, color="#047857", linewidth=2.2, label=f"Rolling Mean (w={window})")
    ax.axhline(0.95, color="#DC2626", linestyle="--", linewidth=1.3, label="Target Threshold (0.95)")

    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Training Timesteps" if "timesteps" in df.columns else "Episode")
    ax.set_ylabel("Delivery Rate")
    ax.set_title("Delivery Rate Over Training")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_total_distance_comparison(
    rl_metrics: Dict[str, Any],
    baselines_metrics: Optional[Dict[str, Any]],
    out_path: Union[str, Path],
) -> Optional[Path]:
    """Plot total_distance_km comparison (mean +- std) across RL, B1, and B2."""
    labels: List[str] = ["RL (PPO)"]
    means: List[float] = [float(rl_metrics.get("total_distance_km_mean", 0.0))]
    stds: List[float] = [float(rl_metrics.get("total_distance_km_std", 0.0))]
    deliv_rates: List[float] = [float(rl_metrics.get("delivery_rate_mean", 0.0))]
    colors = ["#2563EB"]

    if baselines_metrics:
        if "B1" in baselines_metrics:
            labels.append("B1 (Nearest)")
            means.append(float(baselines_metrics["B1"].get("total_distance_km_mean", 0.0)))
            stds.append(float(baselines_metrics["B1"].get("total_distance_km_std", 0.0)))
            deliv_rates.append(float(baselines_metrics["B1"].get("delivery_rate_mean", 0.0)))
            colors.append("#F59E0B")
        if "B2" in baselines_metrics:
            labels.append("B2 (Min Insertion)")
            means.append(float(baselines_metrics["B2"].get("total_distance_km_mean", 0.0)))
            stds.append(float(baselines_metrics["B2"].get("total_distance_km_std", 0.0)))
            deliv_rates.append(float(baselines_metrics["B2"].get("delivery_rate_mean", 0.0)))
            colors.append("#10B981")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        means,
        yerr=stds,
        capsize=6,
        color=colors,
        alpha=0.88,
        edgecolor="#1F2937",
        linewidth=0.8,
        width=0.52,
    )

    for bar, m, s, dr in zip(bars, means, stds, deliv_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + max(means) * 0.02,
            f"{m:.1f} ± {s:.1f} km\n(DR={dr:.2%})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Distance (km)")
    ax.set_title("Total Distance Comparison (RL vs Baselines)")
    ax.set_ylim(0.0, max(m + s for m, s in zip(means, stds)) * 1.22 + 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_detour_distribution(
    rl_metrics: Dict[str, Any],
    baselines_metrics: Optional[Dict[str, Any]],
    out_path: Union[str, Path],
) -> Optional[Path]:
    """Plot histogram distribution of per-order insertion detours (delta_km)."""
    series: List[tuple] = []
    rl_detours = rl_metrics.get("detours_km_all", [])
    if rl_detours:
        series.append(("RL (PPO)", rl_detours, "#2563EB"))

    if baselines_metrics:
        if "B1" in baselines_metrics and baselines_metrics["B1"].get("detours_km_all"):
            series.append(("B1 (Nearest)", baselines_metrics["B1"]["detours_km_all"], "#F59E0B"))
        if "B2" in baselines_metrics and baselines_metrics["B2"].get("detours_km_all"):
            series.append(
                ("B2 (Min Insertion)", baselines_metrics["B2"]["detours_km_all"], "#10B981")
            )

    if not series:
        return None

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    all_vals = [v for _, vals, _ in series for v in vals]
    max_val = max(all_vals) if all_vals else 1.0
    bins = np.linspace(0.0, max(1.0, max_val), 25)

    for label, vals, col in series:
        ax.hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.38,
            color=col,
            edgecolor=col,
            linewidth=1.0,
            label=f"{label} (mean={np.mean(vals):.2f} km)",
        )
        ax.axvline(float(np.mean(vals)), color=col, linestyle="--", linewidth=1.6)

    ax.set_xlabel("Insertion Detour delta_km (km)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Per-Order Insertion Detours")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_driver_load_heatmap(
    rl_metrics: Dict[str, Any],
    capacity_kg: float,
    out_path: Union[str, Path],
) -> Optional[Path]:
    """Plot heatmap of mean driver load (kg) across evaluation episodes."""
    matrix = rl_metrics.get("per_driver_load_matrix_kg")
    if not matrix:
        return None

    arr = np.array(matrix, dtype=float)  # shape: (n_episodes, n_drivers)
    if arr.ndim != 2 or arr.size == 0:
        return None

    # Limit displayed episodes cleanly if very large
    arr_plot = arr[:40].T  # shape: (n_drivers, episodes)
    n_drivers, n_eps = arr_plot.shape

    fig, ax = plt.subplots(figsize=(max(7.0, n_eps * 0.25 + 2.5), max(4.0, n_drivers * 0.45 + 1.5)), dpi=140)
    im = ax.imshow(arr_plot, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(1.0, capacity_kg))

    ax.set_yticks(range(n_drivers))
    ax.set_yticklabels([f"V{i}" for i in range(n_drivers)])
    ax.set_xlabel("Evaluation Episode Index")
    ax.set_ylabel("Driver")
    ax.set_title(f"Mean Driver Load Heatmap (kg, capacity={capacity_kg:.0f} kg)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean Committed Load (kg)")
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
