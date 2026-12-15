from __future__ import annotations
from ..simulator.driver_manager import DriverManager
from ..simulator.road_graph import RoadGraph
from ..simulator.order_generator import Order
from ..solver.insertion import insert_order

"""Parameterized state encoder producing normalized [0, 1] observation vectors."""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

class StateEncoder:
    """Encodes simulator state and current pending order into a normalized float32 vector.

    All dimensions and normalization constants are derived strictly from config:
    - Per driver (12 features * drivers.count):
        1. x coordinate / max_coord
        2. y coordinate / max_coord
        3. current committed load in kg / capacity_kg
        4. remaining capacity in kg / capacity_kg
        5. remaining route length in km / map_diameter_km (clipped to [0, 1])
        6. active orders count / max_orders_ref (clipped to [0, 1])
        7. minimum slack until due_time / time_ref (clipped to [0, 1])
        8. idle flag (1.0 if idle else 0.0)
        9. distance to current order pickup C / map_diameter_km (0.0 if no order)
       10. weight feasibility flag (1.0 if remaining_capacity >= order.weight_kg else 0.0)
       11. remaining route duration until completion / time_ref (clipped to [0, 1])
       12. insertion feasibility flag (1.0 if cheapest insertion is feasible else 0.0)
    - Current pending order (7 features, zeros if None):
        1. pickup x / max_coord
        2. pickup y / max_coord
        3. delivery x / max_coord
        4. delivery y / max_coord
        5. (ready_time - current_time) / time_ref (clipped to [0, 1])
        6. (due_time - current_time) / time_ref (clipped to [0, 1])
        7. weight_kg / capacity_kg (clipped to [0, 1])
    - Global context (2 features):
        1. episode progress (spawned_orders / total_orders)
        2. normalized road congestion factor
    """

    DRIVER_FEATURE_COUNT = 12
    ORDER_FEATURE_COUNT = 7
    GLOBAL_FEATURE_COUNT = 2

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.map_size = int(config["map"]["size"])
        self.n_drivers = int(config["drivers"]["count"])
        self.capacity_kg = float(config["drivers"]["capacity_kg"])
        self.edge_length_km = float(config.get("road", {}).get("edge_length_km", 1.0))

        ready_w = config["time"]["ready_window"]
        due_w = config["time"]["due_window"]
        self.time_ref = float(max(1.0, float(ready_w[1]) + float(due_w[1])))

        min_weight_kg = float(config.get("orders", {}).get("weight_min_kg", 8.0))
        self.max_orders_ref = float(max(1.0, self.capacity_kg / max(1.0, min_weight_kg)))

        self.max_coord = float(max(1, self.map_size - 1))
        self.map_diameter_km = float(max(1.0, 2 * (self.map_size - 1) * self.edge_length_km))
        self.observation_dim = (
            self.n_drivers * self.DRIVER_FEATURE_COUNT
            + self.ORDER_FEATURE_COUNT
            + self.GLOBAL_FEATURE_COUNT
        )

    def encode(
        self,
        *,
        driver_manager: "DriverManager",
        graph: "RoadGraph",
        new_order: Optional["Order"],
        current_time: float,
        spawned_count: int,
        total_orders: int,
        feasibility_flags: Optional[List[float]] = None,
    ) -> np.ndarray:
        """Encode current world state and pending order into a float32 vector in [0, 1]."""
        features = np.zeros(self.observation_dim, dtype=np.float32)
        idx = 0

        for d_idx, drv in enumerate(driver_manager.drivers):
            min_slack = driver_manager.min_order_slack(drv, current_time, self.time_ref)
            dist_to_pickup = (
                graph.shortest_path_km(drv.location, new_order.pickup)
                if new_order is not None
                else 0.0
            )
            can_fit = (
                1.0
                if (
                    new_order is not None
                    and drv.remaining_capacity_kg + 1e-9 >= new_order.weight_kg
                )
                else 0.0
            )
            if feasibility_flags is not None:
                insert_ok = float(feasibility_flags[d_idx])
            elif new_order is not None and can_fit > 0.5:
                s_node, s_off, s_time = driver_manager.effective_start_state(
                    drv, current_time
                )
                _, _, feasible = insert_order(
                    drv.route,
                    new_order,
                    graph,
                    current_time=s_time,
                    start_node=s_node,
                    start_offset_km=s_off,
                    capacity_kg=drv.capacity_kg,
                    committed_weight_kg=drv.committed_weight_kg,
                )
                insert_ok = 1.0 if feasible else 0.0
            else:
                insert_ok = 0.0

            route_rem_min = (
                max(0.0, drv.route.eta_per_waypoint[-1] - current_time)
                if drv.route.eta_per_waypoint
                else 0.0
            )
            features[idx] = np.clip(drv.location[0] / self.max_coord, 0.0, 1.0)
            features[idx + 1] = np.clip(drv.location[1] / self.max_coord, 0.0, 1.0)
            features[idx + 2] = np.clip(drv.committed_weight_kg / self.capacity_kg, 0.0, 1.0)
            features[idx + 3] = np.clip(drv.remaining_capacity_kg / self.capacity_kg, 0.0, 1.0)
            features[idx + 4] = np.clip(drv.route.total_distance / self.map_diameter_km, 0.0, 1.0)
            features[idx + 5] = np.clip(drv.active_order_count / self.max_orders_ref, 0.0, 1.0)
            features[idx + 6] = np.clip(min_slack / self.time_ref, 0.0, 1.0)
            features[idx + 7] = 1.0 if drv.is_idle else 0.0
            features[idx + 8] = np.clip(dist_to_pickup / self.map_diameter_km, 0.0, 1.0)
            features[idx + 9] = can_fit
            features[idx + 10] = np.clip(route_rem_min / self.time_ref, 0.0, 1.0)
            features[idx + 11] = insert_ok
            idx += self.DRIVER_FEATURE_COUNT

        if new_order is not None:
            features[idx] = np.clip(new_order.pickup[0] / self.max_coord, 0.0, 1.0)
            features[idx + 1] = np.clip(new_order.pickup[1] / self.max_coord, 0.0, 1.0)
            features[idx + 2] = np.clip(new_order.delivery[0] / self.max_coord, 0.0, 1.0)
            features[idx + 3] = np.clip(new_order.delivery[1] / self.max_coord, 0.0, 1.0)
            features[idx + 4] = np.clip(
                (new_order.ready_time - current_time) / self.time_ref, 0.0, 1.0
            )
            features[idx + 5] = np.clip(
                (new_order.due_time - current_time) / self.time_ref, 0.0, 1.0
            )
            features[idx + 6] = np.clip(new_order.weight_kg / self.capacity_kg, 0.0, 1.0)
        idx += self.ORDER_FEATURE_COUNT

        features[idx] = np.clip(spawned_count / max(1, total_orders), 0.0, 1.0)
        features[idx + 1] = np.clip(graph.average_congestion() / 2.0, 0.0, 1.0)

        if not np.all(np.isfinite(features)):
            raise ValueError("Encoded state contains non-finite values.")
        if np.any(features < 0.0) or np.any(features > 1.0):
            raise ValueError("Encoded state values fell outside [0, 1].")

        return features

def encode_state(world: Any, new_order: Optional["Order"]) -> np.ndarray:
    """Functional contract wrapper around StateEncoder for DeliveryEnv or world objects."""
    encoder: StateEncoder = getattr(world, "encoder", None) or StateEncoder(world.config)
    return encoder.encode(
        driver_manager=world.driver_manager,
        graph=world.graph,
        new_order=new_order,
        current_time=world.current_time,
        spawned_count=world.next_order_idx,
        total_orders=len(world.all_orders),
    )
