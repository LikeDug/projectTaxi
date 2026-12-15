from __future__ import annotations
from ..simulator.order_generator import Order
from ..solver.insertion import insert_order

"""Baseline B1: Greedy nearest feasible driver selector."""

from typing import Any, Optional, Tuple

def select_driver_nearest(world: Any, order: Optional[Order]) -> int:
    """B1: Choose the feasible driver closest to the pickup node C.

    Checks both remaining kg capacity and feasible insertion (ready_time, due_time).
    Tie-breaks deterministically by lowest driver id. Returns ``drivers.count``
    (reject) if no driver has a feasible insertion.
    """
    driver_manager = world.driver_manager
    graph = world.graph
    current_time = float(world.current_time)
    n_drivers = len(driver_manager.drivers)

    if order is None:
        return n_drivers

    best_key: Optional[Tuple[float, int]] = None
    best_driver: Optional[int] = None

    for drv in driver_manager.drivers:
        if not driver_manager.can_fit_order(drv.id, order):
            continue
        start_node, start_offset_km, start_time = driver_manager.effective_start_state(
            drv, current_time
        )
        _, _, feasible = insert_order(
            drv.route,
            order,
            graph,
            current_time=start_time,
            start_node=start_node,
            start_offset_km=start_offset_km,
            capacity_kg=drv.capacity_kg,
            committed_weight_kg=drv.committed_weight_kg,
        )
        if not feasible:
            continue

        dist_to_pickup = graph.shortest_path_km(drv.location, order.pickup)
        key = (round(dist_to_pickup, 9), drv.id)
        if best_key is None or key < best_key:
            best_key = key
            best_driver = drv.id

    return best_driver if best_driver is not None else n_drivers

class NearestDriverBaseline:
    """Callable policy wrapper for Baseline B1 compatible with evaluation loops."""

    name = "B1_Nearest"

    def select_action(self, env: Any) -> int:
        return select_driver_nearest(env, env.current_order)
