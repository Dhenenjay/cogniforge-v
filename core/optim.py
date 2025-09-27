"""Waypoint optimization via CMA-ES."""

from __future__ import annotations

import multiprocessing as mp
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pybullet as p
import torch

from .dataset import collect_dataset
from .simulator import RobotSimulator
from .training import fit_bc

try:
    import cma
except ImportError:  # pragma: no cover
    cma = None

_CMA_COST_FN: Optional[Callable[[np.ndarray], float]] = None
_CMA_COST_SHAPE: Optional[tuple[int, ...]] = None


def _cost_worker_init(cost_fn: Callable[[np.ndarray], float], shape: tuple[int, ...]) -> None:
    global _CMA_COST_FN, _CMA_COST_SHAPE
    _CMA_COST_FN = cost_fn
    _CMA_COST_SHAPE = shape


def _cost_worker(flat: np.ndarray) -> float:
    if _CMA_COST_FN is None or _CMA_COST_SHAPE is None:
        raise RuntimeError("Cost worker not initialized")
    waypoint_matrix = np.reshape(flat, _CMA_COST_SHAPE)
    return float(_CMA_COST_FN(waypoint_matrix))


def optimize_waypoints_cma(
    cost_fn: Callable[[np.ndarray], float],
    W0: Iterable[Sequence[float]],
    bounds: tuple[Sequence[float], Sequence[float]],
    *,
    budget_iters: int = 40,
    popsize: int = 12,
    sigma: float = 0.1,
    progress_cb: Optional[Callable[[int, float], None]] = None,
    processes: int = 0,
    target_cost: Optional[float] = None,
) -> np.ndarray:
    """Use CMA-ES to minimize `cost_fn` over flattened waypoints."""

    if cma is None:
        raise ImportError("cma package is required for optimize_waypoints_cma")

    W0_array = np.asarray(W0, dtype=np.float64)
    if W0_array.ndim != 2:
        raise ValueError("W0 must be a 2D array-like of waypoints")

    lower = np.asarray(bounds[0], dtype=np.float64)
    upper = np.asarray(bounds[1], dtype=np.float64)
    if lower.shape != upper.shape:
        raise ValueError("Bounds must have matching shapes")
    if lower.size != W0_array.size:
        raise ValueError("Bounds must match flattened waypoint length")

    x0 = W0_array.flatten()

    es = cma.CMAEvolutionStrategy(
        x0,
        sigma,
        {
            "bounds": [lower.tolist(), upper.tolist()],
            "popsize": popsize,
        },
    )

    pool: Optional[mp.pool.Pool] = None
    if processes > 0:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(
            processes, initializer=_cost_worker_init, initargs=(cost_fn, W0_array.shape)
        )

    best_flat = x0.copy()
    best_cost = float("inf")

    try:
        for iteration in range(budget_iters):
            solutions = es.ask()
            flat_solutions = [np.asarray(sol, dtype=np.float64) for sol in solutions]

            if pool is not None:
                values = pool.map(_cost_worker, flat_solutions)
            else:
                values = [float(cost_fn(np.reshape(sol, W0_array.shape))) for sol in flat_solutions]

            es.tell(solutions, values)

            for sol, val in zip(flat_solutions, values):
                if val < best_cost:
                    best_cost = float(val)
                    best_flat = sol

            if progress_cb is not None:
                progress_cb(iteration, best_cost)

            if target_cost is not None and best_cost <= target_cost:
                break
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return np.reshape(best_flat, W0_array.shape).astype(np.float64)


def optimize_and_refit_bc(
    policy: torch.nn.Module,
    sim: RobotSimulator,
    cost_fn: Callable[[np.ndarray], float],
    W0: Iterable[Sequence[float]],
    bounds: tuple[Sequence[float], Sequence[float]],
    expert_builder: Callable[[np.ndarray], Callable[[RobotSimulator], None]],
    *,
    budget_iters: int = 40,
    popsize: int = 12,
    sigma: float = 0.1,
    progress_cb: Optional[Callable[[int, float], None]] = None,
    processes: int = 0,
    target_cost: Optional[float] = None,
    bc_epochs: int = 5,
    bc_batch: int = 128,
    bc_lr: float = 1e-3,
) -> np.ndarray:
    """Optimize waypoints, regenerate expert demos, and refit the policy."""

    best = optimize_waypoints_cma(
        cost_fn,
        W0,
        bounds,
        budget_iters=budget_iters,
        popsize=popsize,
        sigma=sigma,
        progress_cb=progress_cb,
        processes=processes,
        target_cost=target_cost,
    )

    expert = expert_builder(best)
    sim.setup()
    X, Y = collect_dataset(sim, expert)
    if X.size == 0 or Y.size == 0:
        raise ValueError("Expert rollout produced no dataset")

    X_tensor = torch.tensor(X, dtype=torch.float32)
    Y_tensor = torch.tensor(Y, dtype=torch.float32)
    fit_bc(policy, X_tensor, Y_tensor, epochs=bc_epochs, batch=bc_batch, lr=bc_lr)
    return best


def trajectory_cost(
    sim: RobotSimulator,
    W: np.ndarray,
    target: Sequence[float],
    *,
    clearance: float = 0.05,
    collision_weight: float = 10.0,
    final_weight: float = 5.0,
) -> float:
    """Evaluate a waypoint set by path length, collision risk, and final error."""

    waypoints = np.asarray(W, dtype=np.float64)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3:
        raise ValueError("W must be an (N, 3) array of Cartesian waypoints")

    if len(waypoints) > 1:
        path_length = float(np.sum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1)))
    else:
        path_length = 0.0

    collision_pen = 0.0
    if clearance > 0.0:
        for point in waypoints:
            start = point.tolist()
            end = start.copy()
            end[2] -= clearance
            hit = p.rayTest(start, end, physicsClientId=sim.connection_id)[0]
            hit_id, hit_fraction = hit[0], hit[2]
            if hit_id >= 0:
                penetration = clearance * (1.0 - float(hit_fraction))
                collision_pen += max(penetration, 0.0)

    target_vec = np.asarray(target, dtype=np.float64)
    if target_vec.shape[0] != 3:
        raise ValueError("target must be a length-3 position")
    final_error = float(np.linalg.norm(waypoints[-1] - target_vec))

    return path_length + collision_weight * collision_pen + final_weight * final_error
