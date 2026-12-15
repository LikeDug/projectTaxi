from __future__ import annotations
from .road_graph import Node, RoadGraph
from .order_generator import Order, OrderStatus

"""Driver fleet state, route representation, and tick-level movement simulation."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

WaypointKind = Literal["pickup", "delivery"]

@dataclass
class Waypoint:
    """Single stop (pickup C or delivery D) along a driver's route."""

    order_id: int
    node: Node
    kind: WaypointKind
    weight_kg: float
    ready_time: float
    due_time: float

@dataclass
class Route:
    """Ordered sequence of remaining waypoints for a driver with cached kinematics."""

    driver_id: int
    waypoints: List[Waypoint] = field(default_factory=list)
    total_distance: float = 0.0
    eta_per_waypoint: List[float] = field(default_factory=list)
    extra_lateness: float = 0.0
    start_node: Optional[Node] = None
    start_offset_km: float = 0.0
    start_time: float = 0.0
    capacity_kg: Optional[float] = None
    committed_weight_kg: float = 0.0

@dataclass
class Driver:
    """Taxi agent state with weight capacity in kg and active route."""

    id: int
    location: Node
    capacity_kg: float
    route: Route
    active_orders: Dict[int, Order] = field(default_factory=dict)
    committed_weight_kg: float = 0.0
    in_transit_weight_kg: float = 0.0
    total_distance_km: float = 0.0
    next_edge_node: Optional[Node] = None
    edge_progress_km: float = 0.0
    location_history: List[Node] = field(default_factory=list)

    @property
    def is_idle(self) -> bool:
        """True if the driver has no remaining waypoints."""
        return len(self.route.waypoints) == 0

    @property
    def remaining_capacity_kg(self) -> float:
        """Remaining available payload in kg."""
        return max(0.0, self.capacity_kg - self.committed_weight_kg)

    @property
    def active_order_count(self) -> int:
        """Number of ASSIGNED + IN_TRANSIT orders on this driver."""
        return len(self.active_orders)

def compute_route_metrics(
    start_node: Node,
    waypoints: List[Waypoint],
    graph: RoadGraph,
    *,
    start_offset_km: float = 0.0,
    start_time: float = 0.0,
) -> Tuple[float, List[float], float]:
    """Simulate route distance, waypoint ETAs, and total lateness deterministically.

    Args:
        start_node: Node where route evaluation starts.
        waypoints: Ordered list of Waypoint objects.
        graph: RoadGraph instance.
        start_offset_km: Distance remaining on current in-progress edge before start_node.
        start_time: Simulation time (minutes) when start_node is reached.

    Returns:
        Tuple of (total_distance_km, eta_per_waypoint, total_lateness_min).
    """
    cur_node = start_node
    t = float(start_time)
    total_dist = float(start_offset_km)
    etas: List[float] = []
    total_lateness = 0.0

    for wp in waypoints:
        leg_km = graph.shortest_path_km(cur_node, wp.node)
        leg_min = graph.travel_time_min(cur_node, wp.node)
        total_dist += leg_km
        t += leg_min

        if wp.kind == "pickup":
            if t < wp.ready_time:
                t = wp.ready_time
        else:
            total_lateness += max(0.0, t - wp.due_time)

        etas.append(t)
        cur_node = wp.node

    return total_dist, etas, total_lateness

class DriverManager:
    """Manages all drivers, weight invariants, route assignments, and tick movement."""

    def __init__(
        self,
        count: int,
        capacity_kg: float,
        graph: RoadGraph,
        *,
        seed: Optional[int] = None,
    ) -> None:
        if int(count) < 1:
            raise ValueError(f"drivers.count must be >= 1, got {count}")
        if float(capacity_kg) <= 0.0:
            raise ValueError(f"drivers.capacity_kg must be > 0, got {capacity_kg}")

        self.count = int(count)
        self.capacity_kg = float(capacity_kg)
        self.graph = graph
        self._rng = np.random.Generator(np.random.PCG64(seed))

        self.drivers: List[Driver] = []
        for idx in range(self.count):
            start_loc = self.graph.random_node(self._rng)
            route = Route(
                driver_id=idx,
                start_node=start_loc,
                capacity_kg=self.capacity_kg,
            )
            self.drivers.append(
                Driver(
                    id=idx,
                    location=start_loc,
                    capacity_kg=self.capacity_kg,
                    route=route,
                    location_history=[start_loc],
                )
            )

    def effective_start_state(
        self, driver: Driver, current_time: float
    ) -> Tuple[Node, float, float]:
        """Return (start_node, start_offset_km, start_time) for route insertion."""
        if driver.next_edge_node is not None and driver.edge_progress_km > 1e-9:
            edge_len, edge_time = self.graph.edge_metrics(
                driver.location, driver.next_edge_node
            )
            rem_km = max(0.0, edge_len - driver.edge_progress_km)
            rem_min = edge_time * (rem_km / edge_len) if edge_len > 0 else 0.0
            return driver.next_edge_node, rem_km, current_time + rem_min
        return driver.location, 0.0, current_time

    def refresh_driver_route(self, driver: Driver, current_time: float) -> None:
        """Recompute cached distance and ETAs on a driver's current route."""
        start_node, start_offset_km, start_time = self.effective_start_state(
            driver, current_time
        )
        dist, etas, lateness = compute_route_metrics(
            start_node,
            driver.route.waypoints,
            self.graph,
            start_offset_km=start_offset_km,
            start_time=start_time,
        )
        driver.route.total_distance = dist
        driver.route.eta_per_waypoint = etas
        driver.route.extra_lateness = lateness
        driver.route.start_node = start_node
        driver.route.start_offset_km = start_offset_km
        driver.route.start_time = start_time
        driver.route.capacity_kg = driver.capacity_kg
        driver.route.committed_weight_kg = driver.committed_weight_kg

    def can_fit_order(self, driver_id: int, order: Order) -> bool:
        """Check whether assigning order respects the kg capacity invariant."""
        driver = self.drivers[driver_id]
        return driver.committed_weight_kg + order.weight_kg <= driver.capacity_kg + 1e-9

    def assign_order(
        self,
        driver_id: int,
        order: Order,
        new_route: Route,
        delta_km: float,
    ) -> None:
        """Commit an inserted order to a driver after feasibility verification."""
        driver = self.drivers[driver_id]
        if driver.committed_weight_kg + order.weight_kg > driver.capacity_kg + 1e-9:
            raise ValueError(
                f"Capacity exceeded for driver {driver_id}: "
                f"{driver.committed_weight_kg} + {order.weight_kg} > {driver.capacity_kg}"
            )

        order.status = OrderStatus.ASSIGNED
        order.assigned_driver = driver_id
        order.delta_km_at_assign = float(delta_km)

        driver.active_orders[order.id] = order
        driver.committed_weight_kg = round(driver.committed_weight_kg + order.weight_kg, 6)
        driver.route = new_route
        driver.route.committed_weight_kg = driver.committed_weight_kg
        driver.route.capacity_kg = driver.capacity_kg

    def has_active_orders(self) -> bool:
        """Return True if any driver still has ASSIGNED or IN_TRANSIT orders."""
        return any(bool(drv.active_orders) for drv in self.drivers)

    def min_order_slack(self, driver: Driver, current_time: float, default_slack: float) -> float:
        """Return minimum (due_time - current_time) among a driver's active orders."""
        if not driver.active_orders:
            return default_slack
        return min(order.due_time - current_time for order in driver.active_orders.values())

    def advance_tick(
        self,
        current_time: float,
        tick_minutes: float,
    ) -> Tuple[List[Order], float]:
        """Advance all drivers along their routes for one tick.

        Args:
            current_time: Simulation clock (minutes) at start of tick.
            tick_minutes: Duration of tick in minutes.

        Returns:
            Tuple of (delivered_orders, total_late_minutes_on_tick).
        """
        t_end = current_time + tick_minutes
        delivered_orders: List[Order] = []
        total_late_minutes = 0.0

        for driver in self.drivers:
            t = current_time
            while t < t_end - 1e-9 and driver.route.waypoints:
                wp = driver.route.waypoints[0]

                # Handle arrival at the next waypoint node when not mid-edge.
                if driver.location == wp.node and driver.edge_progress_km <= 1e-9:
                    driver.next_edge_node = None
                    driver.edge_progress_km = 0.0
                    order = driver.active_orders.get(wp.order_id)

                    if wp.kind == "pickup":
                        if t < wp.ready_time - 1e-9:
                            wait_until = min(t_end, wp.ready_time)
                            t = wait_until
                            if t < wp.ready_time - 1e-9:
                                break
                        if order is not None and order.status == OrderStatus.ASSIGNED:
                            order.status = OrderStatus.IN_TRANSIT
                            order.pickup_time = t
                            driver.in_transit_weight_kg = round(
                                driver.in_transit_weight_kg + order.weight_kg, 6
                            )
                        driver.route.waypoints.pop(0)
                    else:
                        if order is not None and order.status in (
                            OrderStatus.ASSIGNED,
                            OrderStatus.IN_TRANSIT,
                        ):
                            late = max(0.0, t - order.due_time)
                            order.delivery_time = t
                            order.status = (
                                OrderStatus.LATE if late > 1e-9 else OrderStatus.DELIVERED
                            )
                            total_late_minutes += late
                            delivered_orders.append(order)

                            driver.active_orders.pop(order.id, None)
                            driver.committed_weight_kg = max(
                                0.0, round(driver.committed_weight_kg - order.weight_kg, 6)
                            )
                            driver.in_transit_weight_kg = max(
                                0.0, round(driver.in_transit_weight_kg - order.weight_kg, 6)
                            )
                        driver.route.waypoints.pop(0)
                    continue

                # Determine the next adjacent road node along the current leg.
                if driver.next_edge_node is not None and driver.edge_progress_km > 1e-9:
                    nxt = driver.next_edge_node
                else:
                    nxt = self.graph.next_step_toward(driver.location, wp.node)
                    if nxt is None:
                        continue
                    driver.next_edge_node = nxt

                edge_len, edge_time = self.graph.edge_metrics(driver.location, nxt)
                rem_frac = max(0.0, 1.0 - (driver.edge_progress_km / edge_len))
                rem_time = edge_time * rem_frac
                dt = min(t_end - t, rem_time)

                dist_covered = edge_len * (dt / edge_time) if edge_time > 0 else edge_len
                driver.total_distance_km += dist_covered
                t += dt

                if dt >= rem_time - 1e-9:
                    driver.location = nxt
                    driver.next_edge_node = None
                    driver.edge_progress_km = 0.0
                    if not driver.location_history or driver.location_history[-1] != nxt:
                        driver.location_history.append(nxt)
                else:
                    driver.edge_progress_km += dist_covered

            if not driver.route.waypoints and driver.edge_progress_km <= 1e-9:
                driver.next_edge_node = None

            self.refresh_driver_route(driver, t_end)

        return delivered_orders, total_late_minutes
