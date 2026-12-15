# RouteRL Training & Evaluation Report (`20261215_010228_seed42`)

## 1. Experiment Configuration
- **Map:** `grid` `11x11`
- **Fleet:** `12` drivers, capacity `120.0 kg`
- **Algorithm:** `MaskablePPO` (`MlpPolicy`)
- **Total Timesteps:** `150000` | **Train Seed:** `42`
- **Evaluation Protocol:** `15` episodes x `5` seeds (`[42, 43, 44, 45, 46]`)

## 2. Key RL Evaluation Metrics

| Metric | Value (mean ± std) |
|---|---|
| `delivery_rate` | 0.9932 ± 0.0083 |
| `on_time_rate` | 0.5493 ± 0.0420 |
| `total_distance_km` | 1026.88 ± 166.22 km |
| `mean_detour_km_per_order` | 10.870 ± 0.439 km |
| `detour_ratio` | 1.495 ± 0.076 |
| `mean_driver_load_kg` | 45.35 ± 4.73 kg |
| `invalid_actions` | 0.00 ± 0.00 |
| `episode_duration_min` (sim time) | 406.6 ± 52.7 min |
| `episode_wall_time_sec` (CPU time) | 0.2044 ± 0.0387 s |
| `episode_reward` | 183.43 ± 117.19 |

## 3. Comparison Against Baselines (B1 & B2)

| Metric | RL (PPO) | B1 (Nearest) | B2 (Min Insertion) |
|---|---|---|---|
| `delivery_rate` | 0.9932 ± 0.0083 | 0.9929 ± 0.0086 | 0.9932 ± 0.0084 |
| `on_time_rate` | 0.5493 ± 0.0420 | 0.5937 ± 0.0494 | 0.5688 ± 0.0590 |
| `total_distance_km` | 1026.88 ± 166.22 km | 776.75 ± 137.26 km | 604.69 ± 100.52 km |
| `mean_detour_km_per_order` | 10.870 ± 0.439 km | 8.209 ± 0.450 km | 6.397 ± 0.281 km |
| `detour_ratio` | 1.495 ± 0.076 | 1.129 ± 0.062 | 0.880 ± 0.044 |
| `mean_driver_load_kg` | 45.35 ± 4.73 kg | 43.29 ± 4.93 kg | 42.20 ± 3.70 kg |
| `invalid_actions` | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `episode_duration_min` | 406.6 ± 52.7 min | 391.3 ± 52.0 min | 381.1 ± 50.3 min |
| `episode_reward` | 183.43 ± 117.19 | 385.21 ± 142.10 | 572.98 ± 125.99 |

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
