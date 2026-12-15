from __future__ import annotations
from ..simulator.order_generator import OrderStatus

"""Static (Matplotlib) and interactive (Folium) episode map rendering."""

import os
import tempfile
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

def render_map(env: Any, mode: str = "static") -> Any:
    """Render road grid, driver trajectories/routes, and order C/D points.

    Args:
        env: Initialized DeliveryEnv instance.
        mode: ``"static"`` (Matplotlib Figure) or ``"interactive"`` (Folium Map).

    Returns:
        Matplotlib ``Figure`` or Folium ``Map``.

    Raises:
        ValueError: If mode is unknown or environment is not initialized.
    """
    if env.graph is None or env.driver_manager is None:
        raise ValueError("Environment must be reset before rendering.")

    if mode == "static":
        return _render_static(env)
    if mode == "interactive":
        return _render_interactive(env)
    raise ValueError(f"Unknown render mode: {mode!r}. Expected 'static' or 'interactive'.")

def _render_static(env: Any) -> plt.Figure:
    """Render static Matplotlib map of grid, driver routes, and orders."""
    size = env.graph.size
    fig, ax = plt.subplots(figsize=(8.5, 8.0), dpi=140)

    # Draw grid roads
    for x in range(size):
        ax.plot([x, x], [0, size - 1], color="#E2E8F0", linewidth=1.0, zorder=1)
    for y in range(size):
        ax.plot([0, size - 1], [y, y], color="#E2E8F0", linewidth=1.0, zorder=1)

    # Plot order pickups (C) and deliveries (D)
    delivered_pickups_x, delivered_pickups_y = [], []
    delivered_deliv_x, delivered_deliv_y = [], []
    rejected_pickups_x, rejected_pickups_y = [], []

    for order in env.all_orders:
        if order.status in (OrderStatus.DELIVERED, OrderStatus.LATE, OrderStatus.IN_TRANSIT, OrderStatus.ASSIGNED):
            delivered_pickups_x.append(order.pickup[0])
            delivered_pickups_y.append(order.pickup[1])
            delivered_deliv_x.append(order.delivery[0])
            delivered_deliv_y.append(order.delivery[1])
        elif order.status == OrderStatus.REJECTED:
            rejected_pickups_x.append(order.pickup[0])
            rejected_pickups_y.append(order.pickup[1])

    if delivered_pickups_x:
        ax.scatter(
            delivered_pickups_x,
            delivered_pickups_y,
            marker="^",
            s=42,
            color="#10B981",
            alpha=0.65,
            label="Pickup (C)",
            zorder=3,
        )
    if delivered_deliv_x:
        ax.scatter(
            delivered_deliv_x,
            delivered_deliv_y,
            marker="s",
            s=36,
            color="#3B82F6",
            alpha=0.65,
            label="Delivery (D)",
            zorder=3,
        )
    if rejected_pickups_x:
        ax.scatter(
            rejected_pickups_x,
            rejected_pickups_y,
            marker="x",
            s=55,
            color="#EF4444",
            alpha=0.85,
            label="Rejected",
            zorder=4,
        )

    # Plot each driver's trajectory and current position
    cmap = plt.get_cmap("tab10" if env.n_drivers <= 10 else "tab20")
    for idx, drv in enumerate(env.driver_manager.drivers):
        color = cmap(idx % cmap.N)
        hist = drv.location_history
        if len(hist) > 1:
            xs = [p[0] for p in hist]
            ys = [p[1] for p in hist]
            # Slight deterministic jitter per driver so overlapping road paths stay visible.
            jitter = (idx - (env.n_drivers - 1) / 2.0) * 0.035
            xs_j = [x + jitter for x in xs]
            ys_j = [y + jitter for y in ys]
            ax.plot(
                xs_j,
                ys_j,
                color=color,
                linewidth=1.8,
                alpha=0.72,
                label=f"V{drv.id} ({drv.total_distance_km:.1f} km)",
                zorder=5,
            )

        # Draw remaining planned waypoints if captured mid-episode
        if drv.route.waypoints:
            rem_nodes = [drv.location] + [wp.node for wp in drv.route.waypoints]
            ax.plot(
                [p[0] for p in rem_nodes],
                [p[1] for p in rem_nodes],
                linestyle="--",
                color=color,
                linewidth=1.5,
                alpha=0.9,
                zorder=6,
            )

        ax.scatter(
            [drv.location[0]],
            [drv.location[1]],
            s=110,
            color=color,
            edgecolors="black",
            linewidths=1.0,
            zorder=7,
        )
        ax.annotate(
            f"V{drv.id}",
            (drv.location[0], drv.location[1]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
            fontweight="bold",
            color="#111827",
            zorder=8,
        )

    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(-0.5, size - 0.5)
    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.set_aspect("equal")
    ax.set_xlabel("Grid X (km)")
    ax.set_ylabel("Grid Y (km)")

    delivered_cnt = len(env.delivered_ids)
    total_cnt = len(env.all_orders)
    total_dist = sum(d.total_distance_km for d in env.driver_manager.drivers)
    ax.set_title(
        f"RouteRL Episode Map ({size}x{size}, {env.n_drivers} drivers, "
        f"cap={env.capacity_kg:.0f} kg)\n"
        f"Delivered: {delivered_cnt}/{total_cnt} | Total Distance: {total_dist:.1f} km",
        fontsize=11,
        pad=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=8,
        frameon=True,
    )
    fig.tight_layout()
    return fig

def _render_interactive(env: Any) -> Any:
    """Render an interactive Folium map mapped onto synthetic geo-coordinates."""
    import folium

    # Map synthetic grid coordinates around an arbitrary reference origin for visualization.
    base_lat, base_lon = 42.8746, 74.5698
    step_deg = 0.008
    m = folium.Map(location=[base_lat, base_lon], zoom_start=13)

    def to_latlon(node: tuple) -> list:
        return [base_lat + node[1] * step_deg, base_lon + node[0] * step_deg]

    colors = [
        "blue", "green", "purple", "orange", "darkred",
        "cadetblue", "darkgreen", "darkblue", "pink", "gray",
    ]
    for idx, drv in enumerate(env.driver_manager.drivers):
        col = colors[idx % len(colors)]
        if len(drv.location_history) > 1:
            folium.PolyLine(
                [to_latlon(p) for p in drv.location_history],
                color=col,
                weight=3,
                opacity=0.75,
                tooltip=f"Driver V{drv.id} ({drv.total_distance_km:.1f} km)",
            ).add_to(m)
        folium.Marker(
            location=to_latlon(drv.location),
            popup=f"Driver V{drv.id}",
            icon=folium.Icon(color=col, icon="car", prefix="fa"),
        ).add_to(m)

    return m

render = render_map
