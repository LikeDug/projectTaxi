# RouteRL Training & Evaluation Report (`20261214_235617_seed42`)

## 1. Experiment Configuration
- **Map:** `grid` `9x9`
- **Fleet:** `8` drivers, capacity `100.0 kg`
- **Algorithm:** `PPO` (`MlpPolicy`)
- **Total Timesteps:** `150000` | **Train Seed:** `42`
- **Evaluation Protocol:** `15` episodes x `5` seeds (`[42, 43, 44, 45, 46]`)

## 2. Key RL Evaluation Metrics

| Metric | Value (mean ± std) |
|---|---|
| `delivery_rate` | 0.8189 ± 0.0999 |
| `on_time_rate` | 0.7448 ± 0.0977 |
| `total_distance_km` | 754.15 ± 148.42 km |
| `mean_detour_km_per_order` | 9.749 ± 0.567 km |
| `detour_ratio` | 1.611 ± 0.210 |
| `mean_driver_load_kg` | 39.80 ± 4.99 kg |
| `invalid_actions` | 17.11 ± 147.16 |
| `episode_duration_min` (sim time) | 366.6 ± 66.1 min |
| `episode_wall_time_sec` (CPU time) | 0.1741 ± 0.1084 s |
| `episode_reward` | 149.82 ± 3747.63 |

## 3. Comparison Against Baselines (B1 & B2)

| Metric | RL (PPO) | B1 (Nearest) | B2 (Min Insertion) |
|---|---|---|---|
| `delivery_rate` | 0.8189 ± 0.0999 | 0.9205 ± 0.0366 | 0.9599 ± 0.0283 |
| `on_time_rate` | 0.7448 ± 0.0977 | 0.5748 ± 0.0474 | 0.6106 ± 0.0546 |
| `total_distance_km` | 754.15 ± 148.42 km | 627.04 ± 104.45 km | 562.93 ± 92.40 km |
| `mean_detour_km_per_order` | 9.749 ± 0.567 km | 7.166 ± 0.405 km | 6.172 ± 0.359 km |
| `detour_ratio` | 1.611 ± 0.210 | 1.197 ± 0.066 | 1.031 ± 0.065 |
| `mean_driver_load_kg` | 39.80 ± 4.99 kg | 60.51 ± 4.37 kg | 58.38 ± 4.04 kg |
| `invalid_actions` | 17.11 ± 147.16 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `episode_duration_min` | 366.6 ± 66.1 min | 382.5 ± 51.2 min | 376.7 ± 48.9 min |
| `episode_reward` | 149.82 ± 3747.63 | 333.15 ± 133.55 | 611.32 ± 151.09 |

> **Note:** RL `delivery_rate` is `0.819` (< 0.95 target threshold). Distance comparison should be interpreted alongside delivery completion.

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
