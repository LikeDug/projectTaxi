from __future__ import annotations

"""Road graph representation and shortest-path / travel-time queries."""

from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

Node = Tuple[int, int]

class RoadGraph:
    """Parameterized 2D grid road network with edge lengths and congestion factors.

    Attributes:
        size: Grid dimension (size x size intersections, size >= 5).
        nodes: Set of graph nodes as (x, y) integer coordinates.
        edges: Mapping of undirected edges (u, v) to length and congestion metadata.
        graph: Underlying NetworkX graph.
    """

    def __init__(
        self,
        size: int,
        congestion_factor: float = 1.0,
        dynamic: bool = False,
        edge_length_km: float = 1.0,
        speed_kmh: float = 30.0,
        seed: Optional[int] = None,
    ) -> None:
        if int(size) < 5:
            raise ValueError(f"map.size must be >= 5, got {size}")
        if edge_length_km <= 0.0:
            raise ValueError(f"edge_length_km must be > 0, got {edge_length_km}")
        if speed_kmh <= 0.0:
            raise ValueError(f"speed_kmh must be > 0, got {speed_kmh}")
        if congestion_factor < 1.0 and not dynamic:
            raise ValueError(
                f"congestion_factor must be >= 1.0 in static mode, got {congestion_factor}"
            )

        self.size: int = int(size)
        self.congestion_factor: float = float(congestion_factor)
        self.dynamic: bool = bool(dynamic)
        self.edge_length_km: float = float(edge_length_km)
        self.speed_kmh: float = float(speed_kmh)
        self._rng = np.random.Generator(np.random.PCG64(seed))

        self.graph: nx.Graph = nx.grid_2d_graph(self.size, self.size)
        self.nodes: Set[Node] = set(self.graph.nodes())
        self.edges: Dict[Tuple[Node, Node], Dict[str, float]] = {}

        for u, v in self.graph.edges():
            cf = self.congestion_factor
            if self.dynamic:
                cf = float(max(1.0, self.congestion_factor * self._rng.uniform(0.9, 1.3)))
            travel_min = (self.edge_length_km * cf / self.speed_kmh) * 60.0
            attrs = {
                "length": self.edge_length_km,
                "congestion_factor": cf,
                "travel_time_min": travel_min,
            }
            self.graph[u][v].update(attrs)
            self.edges[(u, v)] = dict(attrs)

        self._is_uniform_static = not self.dynamic
        self._node_list: List[Node] = sorted(self.nodes)
        self._dist_cache: Dict[Tuple[Node, Node], float] = {}
        self._time_cache: Dict[Tuple[Node, Node], float] = {}

        if not self._is_uniform_static:
            self._rebuild_caches()

    def _rebuild_caches(self) -> None:
        """Precompute shortest paths for dynamic/non-uniform graphs."""
        self._dist_cache.clear()
        self._time_cache.clear()
        for src in self._node_list:
            dists = nx.single_source_dijkstra_path_length(self.graph, src, weight="length")
            times = nx.single_source_dijkstra_path_length(
                self.graph, src, weight="travel_time_min"
            )
            for dst, d_val in dists.items():
                self._dist_cache[(src, dst)] = float(d_val)
            for dst, t_val in times.items():
                self._time_cache[(src, dst)] = float(t_val)

    @property
    def max_coord(self) -> int:
        """Maximum coordinate value along each axis."""
        return self.size - 1

    @property
    def diameter_km(self) -> float:
        """Manhattan diameter of the grid in kilometers."""
        return float(2 * (self.size - 1) * self.edge_length_km)

    def validate_node(self, node: Node) -> None:
        """Raise ValueError if node does not belong to the graph."""
        if node not in self.nodes:
            raise ValueError(f"Node {node} is outside the {self.size}x{self.size} graph.")

    def shortest_path_km(self, u: Node, v: Node) -> float:
        """Return shortest path distance in kilometers between nodes u and v."""
        if u == v:
            return 0.0
        if self._is_uniform_static:
            return float((abs(u[0] - v[0]) + abs(u[1] - v[1])) * self.edge_length_km)
        return self._dist_cache[(u, v)]

    def travel_time_min(self, u: Node, v: Node) -> float:
        """Return shortest travel time in minutes between u and v with congestion."""
        if u == v:
            return 0.0
        if self._is_uniform_static:
            dist_km = (abs(u[0] - v[0]) + abs(u[1] - v[1])) * self.edge_length_km
            return float((dist_km * self.congestion_factor / self.speed_kmh) * 60.0)
        return self._time_cache[(u, v)]

    def edge_metrics(self, u: Node, v: Node) -> Tuple[float, float]:
        """Return (length_km, travel_time_min) for an adjacent road edge (u, v)."""
        data = self.graph.get_edge_data(u, v)
        if data is None:
            raise ValueError(f"No edge between {u} and {v}")
        return float(data["length"]), float(data["travel_time_min"])

    def shortest_path(self, u: Node, v: Node) -> List[Node]:
        """Return deterministic node sequence along shortest path from u to v."""
        if u == v:
            return [u]
        if self._is_uniform_static:
            path = [u]
            cx, cy = u
            tx, ty = v
            while cx != tx:
                cx += 1 if tx > cx else -1
                path.append((cx, cy))
            while cy != ty:
                cy += 1 if ty > cy else -1
                path.append((cx, cy))
            return path
        return nx.shortest_path(self.graph, u, v, weight="travel_time_min")

    def next_step_toward(self, u: Node, v: Node) -> Optional[Node]:
        """Return immediate neighbor node of u on shortest path to v, or None if u == v."""
        if u == v:
            return None
        if self._is_uniform_static:
            if u[0] != v[0]:
                return (u[0] + (1 if v[0] > u[0] else -1), u[1])
            return (u[0], u[1] + (1 if v[1] > u[1] else -1))
        path = self.shortest_path(u, v)
        return path[1] if len(path) > 1 else None

    def average_congestion(self) -> float:
        """Return mean congestion factor across all graph edges."""
        if self._is_uniform_static:
            return self.congestion_factor
        vals = [attrs["congestion_factor"] for attrs in self.edges.values()]
        return float(sum(vals) / max(1, len(vals)))

    def random_node(self, rng: np.random.Generator) -> Node:
        """Sample a node uniformly at random using the provided generator."""
        x = int(rng.integers(0, self.size))
        y = int(rng.integers(0, self.size))
        return (x, y)
