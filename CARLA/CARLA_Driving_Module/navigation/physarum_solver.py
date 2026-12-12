

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

try:
    from scipy.sparse import csr_matrix  # type: ignore[import-not-found]
    from scipy.sparse.linalg import spsolve  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    csr_matrix = None
    spsolve = None


Point2D = Tuple[float, float]


@dataclass(frozen=True)
class PhysarumConfig:
    """Hyperparameters for the Dynamic Physarum Solver."""

    mu: float = 1.15
    gamma: float = 1.0
    dt: float = 0.5
    flux_injection: float = 1.0
    min_conductivity: float = 1e-7
    initial_conductivity: float = 1.0
    explore_floor: float = 0.35
    warm_blend_same_dest: float = 0.25
    warm_blend_new_dest: float = 0.70
    warm_blend_env_change: float = 0.75
    cold_iterations: int = 45
    warm_iterations: int = 25
    tolerance: float = 1e-4


@dataclass(frozen=True)
class DynamicObstacle:
    """Represents a dynamic hazard, blocked lane, or traffic penalty zone."""

    obstacle_id: str
    x: float
    y: float
    radius_m: float = 8.0
    penalty_factor: float = 500.0


@dataclass
class PhysarumDiagnostics:
    """Runtime telemetry produced by each Dynamic Physarum solve."""

    algorithm: str = "Dynamic Physarum Solver"
    iterations: int = 0
    converged: bool = False
    max_delta: float = 0.0
    active_tubes: int = 0
    total_tubes: int = 0
    warm_started: bool = False
    active_obstacles: int = 0
    solve_time_ms: float = 0.0
    path_length_m: float = 0.0


@dataclass
class PhysarumResult:
    """Result returned by DynamicPhysarumSolver.solve()."""

    success: bool
    path: List[Point2D]
    total_distance_m: float
    diagnostics: PhysarumDiagnostics
    error_message: str = ""


@dataclass
class _MacroEdge:
    """Contracted road corridor between two topological terminal nodes."""

    u: Point2D
    v: Point2D
    length_m: float
    chain: List[Point2D]
    min_x: float
    max_x: float
    min_y: float
    max_y: float


def _polyline_length(coords: List[Point2D]) -> float:
    return sum(
        math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
        for i in range(len(coords) - 1)
    )


def _point_to_segment_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    cx = ax + t * abx
    cy = ay + t * aby
    return (px - cx) ** 2 + (py - cy) ** 2


def _chain_hits_obstacle(chain: List[Point2D], obs: DynamicObstacle) -> bool:
    r = max(0.5, float(obs.radius_m))
    r_sq = r * r
    ox, oy = float(obs.x), float(obs.y)
    for i in range(len(chain) - 1):
        ax, ay = chain[i]
        bx, by = chain[i + 1]
        if _point_to_segment_dist_sq(ox, oy, ax, ay, bx, by) <= r_sq:
            return True
    return False


class DynamicPhysarumSolver:
    """Dynamic Physarum Solver (Slime Mold Algorithm) over a NetworkX road graph.

    Contracts degree-2 road chains into exact-length macro-edges, solves the
    Kirchhoff nodal pressure equations iteratively to adapt tube conductivities,
    and retains conductivity memory across dynamic updates (moving origin,
    destination changes, and dynamic obstacle penalties).
    """

    def __init__(
        self,
        graph: nx.Graph,
        config: Optional[PhysarumConfig] = None,
    ):
        self.graph = graph
        self.config = config or PhysarumConfig()

        self._terminals: set[Point2D] = set()
        self._macro_edges: List[_MacroEdge] = []
        self._node_to_macro: Dict[Point2D, Tuple[int, int]] = {}
        self._base_conductivities: np.ndarray = np.empty(0, dtype=np.float64)
        self._obstacles: Dict[str, DynamicObstacle] = {}
        self._last_dest: Optional[Point2D] = None
        self._last_obstacle_sig: Tuple[Tuple[str, float, float, float, float], ...] = ()
        self._has_solved: bool = False

        self._contract_graph()

    def _contract_graph(self) -> None:
        """Contracts degree-2 chains into macro-edges preserving exact geometry."""
        g = self.graph
        if g.number_of_nodes() == 0:
            self._terminals = set()
            self._macro_edges = []
            self._node_to_macro = {}
            self._base_conductivities = np.empty(0, dtype=np.float64)
            return

        terminals = {n for n, deg in g.degree() if deg != 2}
        visited_edges: set[Tuple[Point2D, Point2D]] = set()
        macro_edges: List[_MacroEdge] = []
        node_to_macro: Dict[Point2D, Tuple[int, int]] = {}

        def _edge_key(a: Point2D, b: Point2D) -> Tuple[Point2D, Point2D]:
            return (a, b) if a < b else (b, a)

        def _trace_from(start_u: Point2D) -> None:
            for v in g.neighbors(start_u):
                ek = _edge_key(start_u, v)
                if ek in visited_edges:
                    continue
                visited_edges.add(ek)
                chain: List[Point2D] = [start_u, v]
                prev, curr = start_u, v
                while curr not in terminals:
                    nbrs = [n for n in g.neighbors(curr) if n != prev]
                    if not nbrs:
                        break
                    nxt = nbrs[0]
                    ek2 = _edge_key(curr, nxt)
                    if ek2 in visited_edges and nxt != start_u:
                        break
                    visited_edges.add(ek2)
                    chain.append(nxt)
                    prev, curr = curr, nxt

                length = max(1e-3, _polyline_length(chain))
                xs = [p[0] for p in chain]
                ys = [p[1] for p in chain]
                eidx = len(macro_edges)
                macro_edges.append(
                    _MacroEdge(
                        u=start_u,
                        v=curr,
                        length_m=length,
                        chain=chain,
                        min_x=min(xs),
                        max_x=max(xs),
                        min_y=min(ys),
                        max_y=max(ys),
                    )
                )
                for k, pt in enumerate(chain):
                    if pt not in terminals:
                        node_to_macro[pt] = (eidx, k)

        for u in terminals:
            _trace_from(u)

        # Guard for pure degree-2 cycles (no degree != 2 vertices in component)
        if len(visited_edges) < g.number_of_edges():
            for u, v in g.edges():
                if _edge_key(u, v) not in visited_edges:
                    terminals.add(u)
                    _trace_from(u)

        self._terminals = terminals
        self._macro_edges = macro_edges
        self._node_to_macro = node_to_macro
        self._base_conductivities = np.full(
            len(macro_edges), self.config.initial_conductivity, dtype=np.float64
        )
        self._has_solved = False

    # ------------------------------------------------------------------
    # Dynamic Obstacle Management
    # ------------------------------------------------------------------
    def add_obstacle(self, obstacle: DynamicObstacle) -> None:
        self._obstacles[obstacle.obstacle_id] = obstacle

    def remove_obstacle(self, obstacle_id: str) -> bool:
        return self._obstacles.pop(obstacle_id, None) is not None

    def set_obstacles(self, obstacles: List[DynamicObstacle]) -> None:
        self._obstacles = {obs.obstacle_id: obs for obs in obstacles}

    def clear_obstacles(self) -> None:
        self._obstacles.clear()

    def list_obstacles(self) -> List[DynamicObstacle]:
        return list(self._obstacles.values())

    def reset_conductivity(self) -> None:
        """Resets slime mold tube memory back to uniform initial state."""
        self._base_conductivities.fill(self.config.initial_conductivity)
        self._has_solved = False
        self._last_dest = None
        self._last_obstacle_sig = ()

    def _obstacle_signature(self) -> Tuple[Tuple[str, float, float, float, float], ...]:
        return tuple(
            sorted(
                (obs.obstacle_id, float(obs.x), float(obs.y), float(obs.radius_m), float(obs.penalty_factor))
                for obs in self._obstacles.values()
            )
        )

    def _compute_chain_penalty(self, chain: List[Point2D], min_x: float, max_x: float, min_y: float, max_y: float) -> float:
        if not self._obstacles:
            return 1.0
        penalty = 1.0
        for obs in self._obstacles.values():
            r = max(0.5, float(obs.radius_m))
            if (
                obs.x + r < min_x
                or obs.x - r > max_x
                or obs.y + r < min_y
                or obs.y - r > max_y
            ):
                continue
            if _chain_hits_obstacle(chain, obs):
                penalty = max(penalty, float(obs.penalty_factor))
        return penalty

    # ------------------------------------------------------------------
    # Core Dynamic Physarum Solver
    # ------------------------------------------------------------------
    def _solve_kirchhoff(
        self,
        num_nodes: int,
        U: np.ndarray,
        V: np.ndarray,
        C: np.ndarray,
        rhs_red: np.ndarray,
        keep_mask: np.ndarray,
        ru: np.ndarray,
        rv: np.ndarray,
    ) -> np.ndarray:
        """Solves the grounded Kirchhoff Laplacian system L_red * p_red = rhs_red."""
        n_red = num_nodes - 1
        diag = np.zeros(n_red, dtype=np.float64)
        mask_u = ru >= 0
        mask_v = rv >= 0
        np.add.at(diag, ru[mask_u], C[mask_u])
        np.add.at(diag, rv[mask_v], C[mask_v])
        # Tiny Tikhonov floor avoids singular matrices if all tubes on a cut-set decay
        diag += 1e-12

        both = mask_u & mask_v
        if csr_matrix is not None and spsolve is not None and n_red > 48:
            ar = np.concatenate([np.arange(n_red), ru[both], rv[both]])
            ac = np.concatenate([np.arange(n_red), rv[both], ru[both]])
            av = np.concatenate([diag, -C[both], -C[both]])
            A = csr_matrix((av, (ar, ac)), shape=(n_red, n_red))
            p_red = np.asarray(spsolve(A, rhs_red), dtype=np.float64)
        else:
            A = np.diag(diag)
            np.add.at(A, (ru[both], rv[both]), -C[both])
            np.add.at(A, (rv[both], ru[both]), -C[both])
            p_red = np.linalg.solve(A, rhs_red)

        p = np.zeros(num_nodes, dtype=np.float64)
        p[keep_mask] = p_red
        return p

    def _extract_path_edges(
        self,
        num_nodes: int,
        U: np.ndarray,
        V: np.ndarray,
        Q: np.ndarray,
        D: np.ndarray,
        L_eff: np.ndarray,
        p: np.ndarray,
        s_idx: int,
        d_idx: int,
    ) -> Optional[List[Tuple[int, int]]]:
        """Extracts a cycle-free path from s_idx to d_idx guided by slime mold flux."""
        adj: List[List[Tuple[int, int, int]]] = [[] for _ in range(num_nodes)]
        for ei in range(len(U)):
            u_i = int(U[ei])
            v_i = int(V[ei])
            if u_i == v_i:
                continue
            adj[u_i].append((v_i, ei, 1))
            adj[v_i].append((u_i, ei, -1))

        # Iterative DFS ordered by positive directional flux, then conductivity, then 1/L_eff
        visited = {s_idx}
        stack: List[Tuple[int, List[Tuple[int, int, int]]]] = []

        def _ordered_neighbors(node: int) -> List[Tuple[int, int, int]]:
            cands = []
            for nb, ei, sgn in adj[node]:
                if nb in visited:
                    continue
                flow = float(Q[ei]) * sgn
                pot_drop = float(p[node] - p[nb])
                # Strongly favor positive-flux / downhill-potential edges; break ties by D and -L_eff
                score = (
                    1 if flow > 1e-12 else 0,
                    round(flow, 10),
                    round(float(D[ei]), 10),
                    pot_drop,
                    -float(L_eff[ei]),
                )
                cands.append((score, nb, ei, sgn))
            cands.sort(key=lambda item: item[0], reverse=True)
            return [(nb, ei, sgn) for _, nb, ei, sgn in cands]

        stack.append((s_idx, _ordered_neighbors(s_idx)))
        chosen_edges: List[Tuple[int, int]] = []

        while stack:
            curr, nbrs = stack[-1]
            if curr == d_idx:
                return chosen_edges
            if not nbrs:
                stack.pop()
                if chosen_edges:
                    chosen_edges.pop()
                continue
            nb, ei, sgn = nbrs.pop(0)
            if nb in visited:
                continue
            visited.add(nb)
            chosen_edges.append((ei, sgn))
            if nb == d_idx:
                return chosen_edges
            stack.append((nb, _ordered_neighbors(nb)))

        return None

    def solve(
        self,
        start_node: Point2D,
        dest_node: Point2D,
        warm_start: bool = True,
        iterations: Optional[int] = None,
    ) -> PhysarumResult:
        """Computes a route between start_node and dest_node using Dynamic Physarum."""
        t0 = time.perf_counter()
        cfg = self.config

        if start_node not in self.graph or dest_node not in self.graph:
            diag = PhysarumDiagnostics(
                total_tubes=len(self._macro_edges),
                active_obstacles=len(self._obstacles),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return PhysarumResult(
                success=False,
                path=[],
                total_distance_m=0.0,
                diagnostics=diag,
                error_message="Start or destination node not present in road graph",
            )

        if start_node == dest_node:
            diag = PhysarumDiagnostics(
                iterations=0,
                converged=True,
                active_tubes=0,
                total_tubes=len(self._macro_edges),
                warm_started=False,
                active_obstacles=len(self._obstacles),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                path_length_m=0.0,
            )
            return PhysarumResult(
                success=True,
                path=[start_node],
                total_distance_m=0.0,
                diagnostics=diag,
            )

        # 1. Split macro-edges if start_node or dest_node are degree-2 interior nodes
        split_targets: Dict[int, List[Tuple[int, Point2D]]] = {}
        for pt in (start_node, dest_node):
            if pt not in self._terminals and pt in self._node_to_macro:
                eidx, k = self._node_to_macro[pt]
                split_targets.setdefault(eidx, []).append((k, pt))

        # Build active edge list with mapping back to base macro-edge index
        active_edges: List[Tuple[Point2D, Point2D, float, float, List[Point2D], int]] = []
        for eidx, me in enumerate(self._macro_edges):
            if eidx not in split_targets:
                if me.u != me.v:
                    pen = self._compute_chain_penalty(me.chain, me.min_x, me.max_x, me.min_y, me.max_y)
                    active_edges.append((me.u, me.v, me.length_m, pen, me.chain, eidx))
            else:
                pts = sorted(set(split_targets[eidx]), key=lambda item: item[0])
                prev_k = 0
                for k, _ in pts:
                    sub = me.chain[prev_k : k + 1]
                    if len(sub) >= 2 and sub[0] != sub[-1]:
                        sub_len = max(1e-3, _polyline_length(sub))
                        xs = [p[0] for p in sub]
                        ys = [p[1] for p in sub]
                        pen = self._compute_chain_penalty(sub, min(xs), max(xs), min(ys), max(ys))
                        active_edges.append((sub[0], sub[-1], sub_len, pen, sub, eidx))
                    prev_k = k
                sub = me.chain[prev_k:]
                if len(sub) >= 2 and sub[0] != sub[-1]:
                    sub_len = max(1e-3, _polyline_length(sub))
                    xs = [p[0] for p in sub]
                    ys = [p[1] for p in sub]
                    pen = self._compute_chain_penalty(sub, min(xs), max(xs), min(ys), max(ys))
                    active_edges.append((sub[0], sub[-1], sub_len, pen, sub, eidx))

        # 2. Restrict solve to the connected component containing start_node
        comp_adj: Dict[Point2D, List[int]] = {}
        for ai, (u, v, _, _, _, _) in enumerate(active_edges):
            comp_adj.setdefault(u, []).append(ai)
            comp_adj.setdefault(v, []).append(ai)

        if start_node not in comp_adj:
            diag = PhysarumDiagnostics(
                total_tubes=len(self._macro_edges),
                active_obstacles=len(self._obstacles),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return PhysarumResult(
                success=False,
                path=[],
                total_distance_m=0.0,
                diagnostics=diag,
                error_message="Start node has no incident edges",
            )

        comp_nodes_set = {start_node}
        bfs_q = [start_node]
        comp_edge_indices: set[int] = set()
        while bfs_q:
            cur = bfs_q.pop()
            for ai in comp_adj.get(cur, []):
                comp_edge_indices.add(ai)
                u, v, _, _, _, _ = active_edges[ai]
                nxt = v if u == cur else u
                if nxt not in comp_nodes_set:
                    comp_nodes_set.add(nxt)
                    bfs_q.append(nxt)

        if dest_node not in comp_nodes_set:
            diag = PhysarumDiagnostics(
                total_tubes=len(self._macro_edges),
                active_obstacles=len(self._obstacles),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return PhysarumResult(
                success=False,
                path=[],
                total_distance_m=0.0,
                diagnostics=diag,
                error_message="Destination is not reachable from start node",
            )

        comp_edges = [active_edges[ai] for ai in sorted(comp_edge_indices)]
        comp_nodes = sorted(comp_nodes_set)
        node_idx = {n: i for i, n in enumerate(comp_nodes)}
        num_nodes = len(comp_nodes)
        num_edges = len(comp_edges)

        U = np.array([node_idx[e[0]] for e in comp_edges], dtype=np.int32)
        V = np.array([node_idx[e[1]] for e in comp_edges], dtype=np.int32)
        L_phys = np.array([e[2] for e in comp_edges], dtype=np.float64)
        penalties = np.array([e[3] for e in comp_edges], dtype=np.float64)
        L_eff = np.maximum(L_phys * penalties, 1e-3)
        parent_macro = np.array([e[5] for e in comp_edges], dtype=np.int32)

        s_idx = node_idx[start_node]
        d_idx = node_idx[dest_node]

        # 3. Initialize conductivities (cold vs dynamic warm-start)
        obs_sig = self._obstacle_signature()
        env_changed = self._has_solved and (obs_sig != self._last_obstacle_sig)
        use_warm = bool(warm_start and self._has_solved)
        if use_warm:
            prev_d = self._base_conductivities[parent_macro]
            same_dest = self._last_dest == dest_node
            if env_changed:
                blend = cfg.warm_blend_env_change
            elif same_dest:
                blend = cfg.warm_blend_same_dest
            else:
                blend = cfg.warm_blend_new_dest
            D = np.maximum(
                cfg.explore_floor,
                (1.0 - blend) * prev_d + blend * cfg.initial_conductivity,
            )
            default_iters = cfg.cold_iterations if env_changed else cfg.warm_iterations
            max_iters = iterations if iterations is not None else default_iters
        else:
            D = np.full(num_edges, cfg.initial_conductivity, dtype=np.float64)
            max_iters = iterations if iterations is not None else cfg.cold_iterations

        max_iters = max(1, int(max_iters))

        # 4. Ground destination pressure (p_dest = 0) and solve iteratively
        keep_mask = np.arange(num_nodes) != d_idx
        rhs = np.zeros(num_nodes, dtype=np.float64)
        rhs[s_idx] = cfg.flux_injection
        rhs[d_idx] = -cfg.flux_injection
        rhs_red = rhs[keep_mask]

        red_map = np.full(num_nodes, -1, dtype=np.int32)
        red_map[keep_mask] = np.arange(num_nodes - 1)
        ru = red_map[U]
        rv = red_map[V]

        p = np.zeros(num_nodes, dtype=np.float64)
        Q = np.zeros(num_edges, dtype=np.float64)
        converged = False
        max_delta = 0.0
        iters_run = 0

        decay = max(0.0, 1.0 - cfg.gamma * cfg.dt)
        for it in range(1, max_iters + 1):
            iters_run = it
            C = D / L_eff
            p = self._solve_kirchhoff(num_nodes, U, V, C, rhs_red, keep_mask, ru, rv)
            Q = C * (p[U] - p[V])
            abs_q = np.abs(Q)
            D_new = np.maximum(
                cfg.min_conductivity,
                decay * D + cfg.dt * (abs_q ** cfg.mu),
            )
            max_delta = float(np.max(np.abs(D_new - D)))
            D = D_new
            if max_delta < cfg.tolerance and it >= 8:
                converged = True
                break

        # Persist conductivity memory back to base macro-edges for dynamic adaptation
        updated_base = self._base_conductivities.copy()
        # Average/max across split segments of the same parent macro-edge
        for ei in range(num_edges):
            pm = int(parent_macro[ei])
            updated_base[pm] = float(D[ei])
        self._base_conductivities = updated_base
        self._has_solved = True
        self._last_dest = dest_node
        self._last_obstacle_sig = obs_sig

        # 5. Extract path backbone & reconstruct full 2m resolution waypoints
        path_edges = self._extract_path_edges(num_nodes, U, V, Q, D, L_eff, p, s_idx, d_idx)
        if not path_edges:
            diag = PhysarumDiagnostics(
                iterations=iters_run,
                converged=converged,
                max_delta=round(max_delta, 6),
                active_tubes=int(np.sum(D > 1e-3)),
                total_tubes=len(self._macro_edges),
                warm_started=use_warm,
                active_obstacles=len(self._obstacles),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return PhysarumResult(
                success=False,
                path=[],
                total_distance_m=0.0,
                diagnostics=diag,
                error_message="Dynamic Physarum Solver failed to extract a connected path",
            )

        full_path: List[Point2D] = []
        total_phys_dist = 0.0
        for idx_step, (ei, sgn) in enumerate(path_edges):
            chain = comp_edges[ei][4]
            seg_pts = chain if sgn > 0 else list(reversed(chain))
            total_phys_dist += float(L_phys[ei])
            if idx_step == 0:
                full_path.extend(seg_pts)
            else:
                full_path.extend(seg_pts[1:])

        solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        diag = PhysarumDiagnostics(
            iterations=iters_run,
            converged=converged,
            max_delta=round(max_delta, 6),
            active_tubes=int(np.sum(D > 1e-3)),
            total_tubes=len(self._macro_edges),
            warm_started=use_warm,
            active_obstacles=len(self._obstacles),
            solve_time_ms=solve_ms,
            path_length_m=round(total_phys_dist, 2),
        )
        return PhysarumResult(
            success=True,
            path=full_path,
            total_distance_m=round(total_phys_dist, 1),
            diagnostics=diag,
        )
