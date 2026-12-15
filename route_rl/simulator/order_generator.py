from __future__ import annotations
from .road_graph import Node

"""Seeded stochastic order generator with weight (kg) and time windows."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

class OrderStatus(str, Enum):
    """Lifecycle states of a pickup-and-delivery order."""

    PENDING = "PENDING"
    ASSIGNED = "ASSIGNED"
    IN_TRANSIT = "IN_TRANSIT"
    DELIVERED = "DELIVERED"
    LATE = "LATE"
    REJECTED = "REJECTED"

@dataclass
class Order:
    """Single pickup-and-delivery order with cargo weight in kg and time windows."""

    id: int
    pickup: Node
    delivery: Node
    weight_kg: float
    spawn_time: float
    ready_time: float
    due_time: float
    direct_distance_km: float
    status: OrderStatus = OrderStatus.PENDING
    assigned_driver: Optional[int] = None
    pickup_time: Optional[float] = None
    delivery_time: Optional[float] = None
    delta_km_at_assign: float = 0.0

    def __post_init__(self) -> None:
        if self.pickup == self.delivery:
            raise ValueError(f"Order {self.id}: pickup and delivery nodes must differ.")
        if self.weight_kg <= 0.0:
            raise ValueError(f"Order {self.id}: weight_kg must be > 0, got {self.weight_kg}.")
        if self.due_time <= self.ready_time:
            raise ValueError(
                f"Order {self.id}: due_time ({self.due_time}) must exceed ready_time ({self.ready_time})."
            )

class OrderGenerator:
    """Deterministic-per-seed generator for dynamic DPDP episodes.

    Generates a sequence of orders for an episode with:
    - uniform random pickup C and delivery D (C != D) on the configured RoadGraph;
    - cargo weight in kg sampled uniformly from [weight_min_kg, weight_max_kg];
    - spawn times spread uniformly across the episode arrival horizon;
    - ready_time = spawn_time + offset from time.ready_window;
    - due_time = ready_time + duration from time.due_window.
    """

    def __init__(
        self,
        graph: RoadGraph,
        *,
        orders_min: int = 60,
        orders_max: int = 120,
        default_orders: int = 90,
        ready_window: Tuple[float, float] = (0.0, 80.0),
        due_window: Tuple[float, float] = (25.0, 75.0),
        weight_min_kg: float = 8.0,
        weight_max_kg: float = 35.0,
        tick_seconds: float = 60.0,
        spawn_interval_ticks: float = 3.0,
        seed: Optional[int] = None,
    ) -> None:
        self.graph = graph
        self.orders_min = int(orders_min)
        self.orders_max = int(orders_max)
        self.default_orders = int(default_orders)
        self.ready_window = (float(ready_window[0]), float(ready_window[1]))
        self.due_window = (float(due_window[0]), float(due_window[1]))
        self.weight_min_kg = float(weight_min_kg)
        self.weight_max_kg = float(weight_max_kg)
        self.tick_min = float(tick_seconds) / 60.0
        self.spawn_interval_min = float(spawn_interval_ticks) * self.tick_min
        self.seed = seed
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def generate_episode_orders(self, num_orders: Optional[int] = None) -> List[Order]:
        """Generate a sorted list of Orders for one episode.

        Args:
            num_orders: Optional explicit order count. When None, sampled uniformly
                in [orders_min, orders_max].

        Returns:
            List of Order objects sorted by spawn_time and id.
        """
        if num_orders is not None:
            n = int(num_orders)
        elif self.orders_min == self.orders_max:
            n = self.orders_min
        else:
            n = int(self._rng.integers(self.orders_min, self.orders_max + 1))

        # Space arrivals across the episode shift so fleet throughput matches demand.
        spawn_times = [float(i) * self.spawn_interval_min for i in range(n)]

        orders: List[Order] = []
        for idx in range(n):
            pickup = self.graph.random_node(self._rng)
            delivery = self.graph.random_node(self._rng)
            while delivery == pickup:
                delivery = self.graph.random_node(self._rng)

            weight_kg = float(
                np.round(self._rng.uniform(self.weight_min_kg, self.weight_max_kg), 2)
            )
            spawn_t = spawn_times[idx]
            ready_offset = float(self._rng.uniform(self.ready_window[0], self.ready_window[1]))
            due_duration = float(self._rng.uniform(self.due_window[0], self.due_window[1]))

            ready_time = spawn_t + ready_offset
            due_time = ready_time + due_duration
            direct_km = self.graph.shortest_path_km(pickup, delivery)

            orders.append(
                Order(
                    id=idx,
                    pickup=pickup,
                    delivery=delivery,
                    weight_kg=weight_kg,
                    spawn_time=spawn_t,
                    ready_time=ready_time,
                    due_time=due_time,
                    direct_distance_km=direct_km,
                )
            )

        return orders
