from __future__ import annotations
from ..simulator.road_graph import Node, RoadGraph
from ..simulator.order_generator import Order
from ..simulator.driver_manager import Route, Waypoint, compute_route_metrics

"""Deterministic cheapest insertion solver with weight (kg) and time-window checks."""

from typing import Optional, Tuple

def insert_order(
    route: Route,
    order: Order,
    graph: RoadGraph,
    *,
    current_time: Optional[float] = None,
    start_node: Optional[Node] = None,
    start_offset_km: Optional[float] = None,
    capacity_kg: Optional[float] = None,
    committed_weight_kg: Optional[float] = None,
) -> Tuple[Route, float, bool]:
    """Find the deterministic cheapest feasible insertion of pickup C and delivery D.

    Evaluates all (i, j) pairs with 0 <= i <= j <= len(route.waypoints), placing
    pickup C at index i and delivery D after C (at index j + 1 in the resulting list).

    Feasibility checks:
    1. Capacity in kg: committed_weight_kg + order.weight_kg <= capacity_kg.
    2. Order precedence: pickup C strictly precedes delivery D.
    3. Hard ready_time: driver waits if arriving before ready_time, so pickup >= ready_time.
    4. Hard due_time for the new order: arrival at D <= order.due_time.

    Tie-breaking key (deterministic):
    ``(delta_km, extra_lateness_existing_orders, i, j)``.

    Args:
        route: Driver's current Route.
        order: New Order to insert.
        graph: RoadGraph for distances and travel times.
        current_time: Optional override for route evaluation start time.
        start_node: Optional override for route start node.
        start_offset_km: Optional override for remaining edge offset in km.
        capacity_kg: Optional override for driver's max capacity in kg.
        committed_weight_kg: Optional override for driver's current committed kg.

    Returns:
        Tuple ``(new_route, delta_km, feasible)``. Never raises on infeasibility;
        returns ``(route, 0.0, False)`` when no valid insertion exists.

    Raises:
        ValueError: If input nodes or order/route metadata are invalid.
    """
    graph.validate_node(order.pickup)
    graph.validate_node(order.delivery)
    if order.pickup == order.delivery:
        raise ValueError("Order pickup and delivery must be distinct.")

    eff_cap = float(capacity_kg if capacity_kg is not None else (route.capacity_kg or 0.0))
    if eff_cap <= 0.0:
        raise ValueError(f"capacity_kg must be > 0, got {eff_cap}")

    eff_committed = float(
        committed_weight_kg
        if committed_weight_kg is not None
        else route.committed_weight_kg
    )
    if eff_committed < -1e-9:
        raise ValueError(f"committed_weight_kg must be >= 0, got {eff_committed}")

    eff_start_node = start_node if start_node is not None else route.start_node
    if eff_start_node is None:
        raise ValueError("Route start_node must be provided.")
    graph.validate_node(eff_start_node)

    eff_offset = float(start_offset_km if start_offset_km is not None else route.start_offset_km)
    eff_time = float(current_time if current_time is not None else route.start_time)

    # 1. Weight capacity invariant (ASSIGNED + IN_TRANSIT <= capacity_kg)
    if eff_committed + order.weight_kg > eff_cap + 1e-9:
        return route, 0.0, False

    old_waypoints = route.waypoints
    old_dist, _, old_lateness = compute_route_metrics(
        eff_start_node,
        old_waypoints,
        graph,
        start_offset_km=eff_offset,
        start_time=eff_time,
    )

    wp_pickup = Waypoint(
        order_id=order.id,
        node=order.pickup,
        kind="pickup",
        weight_kg=order.weight_kg,
        ready_time=order.ready_time,
        due_time=order.due_time,
    )
    wp_delivery = Waypoint(
        order_id=order.id,
        node=order.delivery,
        kind="delivery",
        weight_kg=order.weight_kg,
        ready_time=order.ready_time,
        due_time=order.due_time,
    )

    n = len(old_waypoints)
    best_key: Optional[Tuple[float, float, int, int]] = None
    best_result: Optional[Tuple[Route, float]] = None

    for i in range(n + 1):
        for j in range(i, n + 1):
            cand_waypoints = (
                old_waypoints[:i]
                + [wp_pickup]
                + old_waypoints[i:j]
                + [wp_delivery]
                + old_waypoints[j:]
            )

            # Evaluate candidate kinematics and check new order's due_time.
            cur_node = eff_start_node
            t = eff_time
            cand_dist = eff_offset
            cand_etas = []
            existing_lateness = 0.0
            feasible = True

            for wp in cand_waypoints:
                leg_km = graph.shortest_path_km(cur_node, wp.node)
                leg_min = graph.travel_time_min(cur_node, wp.node)
                cand_dist += leg_km
                t += leg_min

                if wp.kind == "pickup":
                    if t < wp.ready_time:
                        t = wp.ready_time
                else:
                    if wp.order_id == order.id:
                        if t > order.due_time + 1e-9:
                            feasible = False
                            break
                    else:
                        existing_lateness += max(0.0, t - wp.due_time)

                cand_etas.append(t)
                cur_node = wp.node

            if not feasible:
                continue

            delta_km = max(0.0, cand_dist - old_dist)
            extra_lateness = max(0.0, existing_lateness - old_lateness)
            key = (round(delta_km, 9), round(extra_lateness, 9), i, j)

            if best_key is None or key < best_key:
                best_key = key
                cand_route = Route(
                    driver_id=route.driver_id,
                    waypoints=cand_waypoints,
                    total_distance=cand_dist,
                    eta_per_waypoint=cand_etas,
                    extra_lateness=existing_lateness,
                    start_node=eff_start_node,
                    start_offset_km=eff_offset,
                    start_time=eff_time,
                    capacity_kg=eff_cap,
                    committed_weight_kg=round(eff_committed + order.weight_kg, 6),
                )
                best_result = (cand_route, delta_km)

    if best_result is None:
        return route, 0.0, False

    return best_result[0], float(best_result[1]), True
