from __future__ import annotations
from ..simulator.order_generator import Order
from ..solver.insertion import insert_order

"""Baseline B2: Greedy minimum cheapest-insertion cost driver selector."""

from typing import Any, Optional, Tuple

def select_driver_min_insertion(world: Any, order: Optional[Order]) -> int:
    """B2: Choose the feasible driver with minimum insertion delta_km.

    Tie-breaks deterministically by (delta_km, extra_lateness, driver_id).
    Returns ``drivers.count`` (reject) if no driver has a feasible insertion.
    """
    driver_manager = world.driver_manager
    graph = world.graph
    current_time = float(world.current_time)
    n_drivers = len(driver_manager.drivers)

    if order is None:
        return n_drivers

    best_key: Optional[Tuple[float, float, int]] = None
    best_driver: Optional[int] = None

    for drv in driver_manager.drivers:
        if not driver_manager.can_fit_order(drv.id, order):
            continue
        start_node, start_offset_km, start_time = driver_manager.effective_start_state(
            drv, current_time
        )
        new_route, delta_km, feasible = insert_order(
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

        key = (round(delta_km, 9), round(new_route.extra_lateness, 9), drv.id)
        if best_key is None or key < best_key:
            best_key = key
            best_driver = drv.id

    return best_driver if best_driver is not None else n_drivers

class MinInsertionBaseline:
    """Callable policy wrapper for Baseline B2 compatible with evaluation loops."""

    name = "B2_MinInsertion"

    def select_action(self, env: Any) -> int:
        return select_driver_min_insertion(env, env.current_order)
