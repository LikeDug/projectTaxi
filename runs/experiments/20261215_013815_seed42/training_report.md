# RouteRL Training & Evaluation Report (`20261215_013815_seed42`)

## 1. Experiment Configuration
- **Map:** `grid` `100x100`
- **Fleet:** `90` drivers, capacity `100.0 kg`
- **Algorithm:** `MaskablePPO` (`MlpPolicy`)
- **Total Timesteps:** `150000` | **Train Seed:** `42`
- **Evaluation Protocol:** `15` episodes x `5` seeds (`[42, 43, 44, 45, 46]`)

## 2. Key RL Evaluation Metrics

| Metric | Value (mean ± std) |
|---|---|
| `delivery_rate` | 0.0000 ± 0.0000 |
| `on_time_rate` | 0.0000 ± 0.0000 |
| `total_distance_km` | 0.00 ± 0.00 km |
| `mean_detour_km_per_order` | 0.000 ± 0.000 km |
| `detour_ratio` | 0.000 ± 0.000 |
| `mean_driver_load_kg` | 0.00 ± 0.00 kg |
| `invalid_actions` | 0.00 ± 0.00 |
| `episode_duration_min` (sim time) | 283.9 ± 47.6 min |
| `episode_wall_time_sec` (CPU time) | 0.4311 ± 0.0703 s |
| `episode_reward` | -571.76 ± 95.19 |

## 3. Comparison Against Baselines (B1 & B2)

| Metric | RL (PPO) | B1 (Nearest) | B2 (Min Insertion) |
|---|---|---|---|
| `delivery_rate` | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| `on_time_rate` | 0.0000 ± 0.0000 | 0.9840 ± 0.0119 | 0.9333 ± 0.0288 |
| `total_distance_km` | 0.00 ± 0.00 km | 6405.23 ± 1087.89 km | 4942.03 ± 844.48 km |
| `mean_detour_km_per_order` | 0.000 ± 0.000 km | 67.238 ± 2.969 km | 51.883 ± 2.753 km |
| `detour_ratio` | 0.000 ± 0.000 | 1.015 ± 0.033 | 0.783 ± 0.032 |
| `mean_driver_load_kg` | 0.00 ± 0.00 kg | 6.66 ± 1.03 kg | 8.64 ± 1.33 kg |
| `invalid_actions` | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `episode_duration_min` | 283.9 ± 47.6 min | 755.9 ± 115.5 min | 855.7 ± 88.2 min |
| `episode_reward` | -571.76 ± 95.19 | 339.39 ± 75.77 | 411.23 ± 108.52 |

> **Note:** RL `delivery_rate` is `0.000` (< 0.95 target threshold). Distance comparison should be interpreted alongside delivery completion.

## 4. Visual Reports

### Learning Curve (Reward / Episode)
![Learning Curve (Reward / Episode)](report_plots/learning_curve.png)

### Delivery Rate Over Training
![Delivery Rate Over Training](report_plots/delivery_rate_training.png)

### Total Distance Comparison (RL vs B1 vs B2)
![Total Distance Comparison (RL vs B1 vs B2)](report_plots/total_distance_comparison.png)

### Distribution of Insertion Detours
![Distribution of Insertion Detours](report_plots/detour_distribution.png)

### Driver Load Heatmap (kg)
![Driver Load Heatmap (kg)](report_plots/driver_load_heatmap.png)

### Typical Evaluation Episode Routes
![Typical Evaluation Episode Routes](report_plots/episode_map.png)
