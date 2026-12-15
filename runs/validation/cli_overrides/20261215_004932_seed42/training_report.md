# RouteRL Training & Evaluation Report (`20261215_004932_seed42`)

## 1. Experiment Configuration
- **Map:** `grid` `11x11`
- **Fleet:** `12` drivers, capacity `120.0 kg`
- **Algorithm:** `MaskablePPO` (`MlpPolicy`)
- **Total Timesteps:** `2048` | **Train Seed:** `42`
- **Evaluation Protocol:** `1` episodes x `5` seeds (`[42, 43, 44, 45, 46]`)

## 2. Key RL Evaluation Metrics

| Metric | Value (mean ± std) |
|---|---|
| `delivery_rate` | 0.9907 ± 0.0118 |
| `on_time_rate` | 0.4891 ± 0.0188 |
| `total_distance_km` | 1022.60 ± 99.62 km |
| `mean_detour_km_per_order` | 10.569 ± 0.359 km |
| `detour_ratio` | 1.429 ± 0.034 |
| `mean_driver_load_kg` | 48.14 ± 4.12 kg |
| `invalid_actions` | 0.00 ± 0.00 |
| `episode_duration_min` (sim time) | 423.4 ± 28.1 min |
| `episode_wall_time_sec` (CPU time) | 0.2031 ± 0.0297 s |
| `episode_reward` | -42.23 ± 96.80 |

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
