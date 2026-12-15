# RouteRL Training & Evaluation Report (`20261215_004049_seed42`)

## 1. Experiment Configuration
- **Map:** `grid` `9x9`
- **Fleet:** `8` drivers, capacity `100.0 kg`
- **Algorithm:** `MaskablePPO` (`MlpPolicy`)
- **Total Timesteps:** `4096` | **Train Seed:** `42`
- **Evaluation Protocol:** `1` episodes x `5` seeds (`[42, 43, 44, 45, 46]`)

## 2. Key RL Evaluation Metrics

| Metric | Value (mean ± std) |
|---|---|
| `delivery_rate` | 0.9584 ± 0.0260 |
| `on_time_rate` | 0.5831 ± 0.0497 |
| `total_distance_km` | 766.40 ± 70.70 km |
| `mean_detour_km_per_order` | 8.204 ± 0.468 km |
| `detour_ratio` | 1.346 ± 0.069 |
| `mean_driver_load_kg` | 60.00 ± 2.88 kg |
| `invalid_actions` | 0.00 ± 0.00 |
| `episode_duration_min` (sim time) | 396.8 ± 32.1 min |
| `episode_wall_time_sec` (CPU time) | 0.2007 ± 0.0254 s |
| `episode_reward` | 370.81 ± 125.02 |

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
