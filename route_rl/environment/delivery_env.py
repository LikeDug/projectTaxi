from __future__ import annotations

from ..utils.config import load_config
from ..simulator.road_graph import RoadGraph
from ..simulator.order_generator import Order, OrderGenerator, OrderStatus
from ..simulator.driver_manager import DriverManager
from ..solver.insertion import insert_order
from ..utils.metrics import compute_episode_metrics
from .state_encoder import StateEncoder
from .reward import compute_reward
from ..visualization.map_renderer import render_map

"""Gymnasium environment for Dynamic Pickup and Delivery with Cheapest Insertion."""

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

class DeliveryEnv(gym.Env):
    """Dynamic Pickup and Delivery Gymnasium environment.

    RL selects which driver (0 .. drivers.count - 1) receives the current pending
    order, or rejects it (action == drivers.count). When a driver is chosen, the
    deterministic cheapest insertion solver embeds pickup C and delivery D into
    the driver's route while respecting kg capacity and time windows.
    """

    metadata = {"render_modes": ["static", "interactive"]}

    def __init__(self, config: Union[Dict[str, Any], str, Path]) -> None:
        super().__init__()
        self.config: Dict[str, Any] = load_config(config)

        self.map_size: int = int(self.config["map"]["size"])
        self.n_drivers: int = int(self.config["drivers"]["count"])
        self.capacity_kg: float = float(self.config["drivers"]["capacity_kg"])
        self.speed_kmh: float = float(self.config["drivers"].get("speed_kmh", 30.0))
        self.tick_seconds: float = float(self.config["time"]["tick_seconds"])
        self.tick_min: float = self.tick_seconds / 60.0

        self.encoder = StateEncoder(self.config)
        self.action_space = spaces.Discrete(self.n_drivers + 1)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.encoder.observation_dim,),
            dtype=np.float32,
        )

        # Runtime episode state (populated in reset)
        self._initialized: bool = False
        self.episode_seed: int = int(self.config.get("seed", 42))
        self.graph: Optional[RoadGraph] = None
        self.driver_manager: Optional[DriverManager] = None
        self.order_generator: Optional[OrderGenerator] = None
        self.all_orders: List[Order] = []
        self.next_order_idx: int = 0
        self.pending_queue: List[Order] = []
        self.current_time: float = 0.0
        self.max_steps: int = 1000
        self.steps_count: int = 0
        self.total_ticks: int = 0
        self.invalid_actions: int = 0
        self.total_delta_km: float = 0.0
        self.assigned_count: int = 0
        self.rejected_count: int = 0
        self.delivered_ids: Set[int] = set()
        self.detours_km: List[float] = []
        self.driver_load_samples_kg: List[np.ndarray] = []
        self.episode_reward: float = 0.0
        self._wall_start: float = 0.0
        self._cached_action_mask: Optional[np.ndarray] = None

    @property
    def current_order(self) -> Optional[Order]:
        """Return the current FIFO pending order awaiting dispatch, or None."""
        return self.pending_queue[0] if self.pending_queue else None

    def action_masks(self) -> np.ndarray:
        """Return feasible driver actions plus the always-valid reject action.

        Masking infeasible assignments prevents PPO from getting stuck on an
        unchanged observation after an invalid action. ``step`` repeats these
        checks as a defensive invariant.
        """
        if self._cached_action_mask is not None:
            return self._cached_action_mask.copy()
        return self._compute_action_mask()

    def _compute_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_drivers + 1, dtype=bool)
        mask[self.n_drivers] = True
        order = self.current_order
        if order is None or self.driver_manager is None or self.graph is None:
            return mask

        for driver in self.driver_manager.drivers:
            if not self.driver_manager.can_fit_order(driver.id, order):
                continue
            start_node, start_offset_km, start_time = (
                self.driver_manager.effective_start_state(driver, self.current_time)
            )
            _, _, feasible = insert_order(
                driver.route,
                order,
                self.graph,
                current_time=start_time,
                start_node=start_node,
                start_offset_km=start_offset_km,
                capacity_kg=driver.capacity_kg,
                committed_weight_kg=driver.committed_weight_kg,
            )
            mask[driver.id] = feasible
        return mask

    def _get_obs(self) -> np.ndarray:
        assert self.driver_manager is not None and self.graph is not None
        self._cached_action_mask = self._compute_action_mask()
        return self.encoder.encode(
            driver_manager=self.driver_manager,
            graph=self.graph,
            new_order=self.current_order,
            current_time=self.current_time,
            spawned_count=self.next_order_idx,
            total_orders=len(self.all_orders),
            feasibility_flags=self._cached_action_mask[:-1].astype(float).tolist(),
        )

    def _spawn_due_orders(self) -> None:
        while self.next_order_idx < len(self.all_orders):
            order = self.all_orders[self.next_order_idx]
            if order.spawn_time <= self.current_time + 1e-9:
                self.pending_queue.append(order)
                self.next_order_idx += 1
            else:
                break

    def _expire_pending_orders(self) -> None:
        still_pending: List[Order] = []
        for order in self.pending_queue:
            if order.due_time < self.current_time - 1e-9:
                order.status = OrderStatus.REJECTED
                self.rejected_count += 1
            else:
                still_pending.append(order)
        self.pending_queue = still_pending

    def _advance_one_tick(self) -> Tuple[List[Order], float]:
        assert self.driver_manager is not None
        # Sample per-driver committed load (kg) at the start of the tick.
        loads = np.array(
            [drv.committed_weight_kg for drv in self.driver_manager.drivers],
            dtype=np.float32,
        )
        self.driver_load_samples_kg.append(loads)

        delivered_raw, late_min = self.driver_manager.advance_tick(
            self.current_time, self.tick_min
        )
        unique_delivered: List[Order] = []
        for order in delivered_raw:
            if order.id not in self.delivered_ids:
                self.delivered_ids.add(order.id)
                unique_delivered.append(order)

        self.current_time += self.tick_min
        self.total_ticks += 1
        self._expire_pending_orders()
        self._spawn_due_orders()
        return unique_delivered, late_min

    def _is_terminated(self) -> bool:
        assert self.driver_manager is not None
        return (
            self.next_order_idx >= len(self.all_orders)
            and not self.pending_queue
            and not self.driver_manager.has_active_orders()
        )

    def _build_info(
        self,
        *,
        invalid: bool = False,
        terminated: bool = False,
        truncated: bool = False,
        delta_km: float = 0.0,
        n_delivered: int = 0,
        late_minutes: float = 0.0,
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "invalid": invalid,
            "steps": self.steps_count,
            "ticks": self.total_ticks,
            "current_time_min": self.current_time,
            "invalid_actions": self.invalid_actions,
            "delta_km": delta_km,
            "n_delivered": n_delivered,
            "late_minutes": late_minutes,
            "pending_queue_len": len(self.pending_queue),
            "spawned": self.next_order_idx,
            "total_orders": len(self.all_orders),
        }
        if terminated or truncated:
            info["episode_metrics"] = self.get_episode_metrics()
        return info

    def get_episode_metrics(self) -> Dict[str, Any]:
        """Compute full episode metrics dictionary for logging and evaluation."""
        assert self.driver_manager is not None
        wall_time_sec = max(0.0, time.perf_counter() - self._wall_start)
        return compute_episode_metrics(
            orders=self.all_orders,
            spawned_count=self.next_order_idx,
            drivers=self.driver_manager.drivers,
            detours_km=self.detours_km,
            load_samples_kg=self.driver_load_samples_kg,
            invalid_actions=self.invalid_actions,
            episode_steps=self.steps_count,
            episode_duration_min=self.current_time,
            episode_wall_time_sec=wall_time_sec,
            episode_reward=self.episode_reward,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment deterministically for a given seed."""
        if seed is not None and int(seed) < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        effective_seed = int(seed) if seed is not None else int(self.config.get("seed", 42))
        super().reset(seed=effective_seed)
        self.episode_seed = effective_seed

        road_cfg = self.config["road"]
        self.graph = RoadGraph(
            size=self.map_size,
            congestion_factor=float(road_cfg["congestion_factor"]),
            dynamic=bool(road_cfg["dynamic"]),
            edge_length_km=float(road_cfg.get("edge_length_km", 1.0)),
            speed_kmh=self.speed_kmh,
            seed=effective_seed,
        )

        self.driver_manager = DriverManager(
            count=self.n_drivers,
            capacity_kg=self.capacity_kg,
            graph=self.graph,
            seed=effective_seed + 1,
        )

        ep_cfg = self.config["episode"]
        time_cfg = self.config["time"]
        ord_cfg = self.config.get("orders", {})
        self.order_generator = OrderGenerator(
            self.graph,
            orders_min=int(ep_cfg["orders_min"]),
            orders_max=int(ep_cfg["orders_max"]),
            default_orders=int(ep_cfg["default"]),
            ready_window=(float(time_cfg["ready_window"][0]), float(time_cfg["ready_window"][1])),
            due_window=(float(time_cfg["due_window"][0]), float(time_cfg["due_window"][1])),
            weight_min_kg=float(ord_cfg.get("weight_min_kg", 8.0)),
            weight_max_kg=float(ord_cfg.get("weight_max_kg", 35.0)),
            tick_seconds=self.tick_seconds,
            seed=effective_seed + 2,
        )

        explicit_n = options.get("num_orders") if options else None
        self.all_orders = self.order_generator.generate_episode_orders(num_orders=explicit_n)

        cfg_max_steps = ep_cfg.get("max_steps")
        if cfg_max_steps is not None:
            self.max_steps = int(cfg_max_steps)
        else:
            self.max_steps = max(500, len(self.all_orders) * 12)

        self.next_order_idx = 0
        self.pending_queue = []
        self.current_time = 0.0
        self.steps_count = 0
        self.total_ticks = 0
        self.invalid_actions = 0
        self.total_delta_km = 0.0
        self.assigned_count = 0
        self.rejected_count = 0
        self.delivered_ids = set()
        self.detours_km = []
        self.driver_load_samples_kg = []
        self.episode_reward = 0.0
        self._wall_start = time.perf_counter()

        self._spawn_due_orders()
        self._initialized = True
        return self._get_obs(), self._build_info()

    def step(
        self, action: Union[int, np.integer]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one dispatch decision and advance simulation."""
        if not self._initialized or self.driver_manager is None or self.graph is None:
            raise RuntimeError("DeliveryEnv.step() called before reset().")

        if isinstance(action, (bool, float, str)) or not isinstance(
            action, (int, np.integer)
        ):
            raise ValueError(f"Action must be an integer in 0..{self.n_drivers}, got {action!r}")

        act = int(action)
        if act < 0 or act > self.n_drivers:
            raise ValueError(f"Action {act} out of valid range 0..{self.n_drivers}.")

        order = self.current_order
        step_delivered: List[Order] = []
        step_late_min = 0.0
        step_delta_km = 0.0
        rejected_flag = False

        if order is not None and act < self.n_drivers:
            driver = self.driver_manager.drivers[act]
            start_node, start_offset_km, start_time = (
                self.driver_manager.effective_start_state(driver, self.current_time)
            )
            new_route, delta_km, feasible = insert_order(
                driver.route,
                order,
                self.graph,
                current_time=start_time,
                start_node=start_node,
                start_offset_km=start_offset_km,
                capacity_kg=driver.capacity_kg,
                committed_weight_kg=driver.committed_weight_kg,
            )

            if not feasible:
                self.invalid_actions += 1
                self.steps_count += 1
                reward = compute_reward({"invalid": True}, self.config)
                self.episode_reward += reward
                truncated = self.steps_count >= self.max_steps
                return (
                    self._get_obs(),
                    reward,
                    False,
                    truncated,
                    self._build_info(invalid=True, truncated=truncated),
                )

            self.pending_queue.pop(0)
            self.driver_manager.assign_order(act, order, new_route, delta_km)
            self.total_delta_km += delta_km
            self.assigned_count += 1
            self.detours_km.append(delta_km)
            step_delta_km = delta_km

        elif order is not None and act == self.n_drivers:
            self.pending_queue.pop(0)
            order.status = OrderStatus.REJECTED
            self.rejected_count += 1
            rejected_flag = True

        # Advance simulation at least one tick, then drain until next pending order
        # or complete episode termination so every RL decision sees a real order.
        delivered, late_min = self._advance_one_tick()
        step_delivered.extend(delivered)
        step_late_min += late_min

        while not self.pending_queue and not self._is_terminated():
            delivered, late_min = self._advance_one_tick()
            step_delivered.extend(delivered)
            step_late_min += late_min

        reward = compute_reward(
            {
                "n_delivered": len(step_delivered),
                "delta_km": step_delta_km,
                "late_minutes": step_late_min,
                "rejected": rejected_flag,
                "invalid": False,
            },
            self.config,
        )
        self.episode_reward += reward
        self.steps_count += 1

        terminated = self._is_terminated()
        truncated = (not terminated) and (self.steps_count >= self.max_steps)

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            self._build_info(
                invalid=False,
                terminated=terminated,
                truncated=truncated,
                delta_km=step_delta_km,
                n_delivered=len(step_delivered),
                late_minutes=step_late_min,
            ),
        )

    def render(self, mode: str = "static") -> Any:
        """Render the current environment state using map_renderer."""

        return render_map(self, mode=mode)

    def clone_config(self) -> Dict[str, Any]:
        """Return a deep copy of the environment's configuration."""
        return copy.deepcopy(self.config)
