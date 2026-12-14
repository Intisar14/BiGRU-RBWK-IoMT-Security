"""Metaheuristic optimizers for BiGRU hyperparameter comparison (Step 11 / Table 10):
PSO, GA, GWO, WOA, HHO, and MPA.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import numpy as np


EvalFn = Callable[[Dict[str, float | int]], Tuple[float, Dict[str, float]]]
DecodeFn = Callable[[np.ndarray], Dict[str, float | int]]


def _init_pop(rng: np.random.Generator, pop_size: int, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return lb + rng.random((pop_size, len(lb))) * (ub - lb)


def run_metaheuristic(
    algo_name: str,
    bounds: List[Tuple[float, float]],
    decoder: DecodeFn,
    objective_fn: EvalFn,
    pop_size: int = 6,
    max_iter: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Run a named metaheuristic optimizer (PSO, GA, GWO, WOA, HHO, MPA)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    b = np.array(bounds, dtype=np.float64)
    lb, ub = b[:, 0], b[:, 1]
    dim = len(bounds)

    X = _init_pop(rng, pop_size, lb, ub)
    fit = np.zeros(pop_size, dtype=np.float64)
    infos: List[Dict[str, float]] = []
    for i in range(pop_size):
        f, info = objective_fn(decoder(X[i]))
        fit[i] = f
        infos.append(info)

    best_idx = int(np.argmin(fit))
    gbest = X[best_idx].copy()
    gbest_fit = float(fit[best_idx])
    gbest_info = dict(infos[best_idx])

    pbest = X.copy()
    pbest_fit = fit.copy()
    vel = np.zeros_like(X)

    for t in range(1, max_iter + 1):
        a = 2.0 * (1.0 - t / max_iter)
        order = np.argsort(fit)
        alpha = X[order[0]].copy()
        beta = X[order[min(1, pop_size - 1)]].copy()
        delta = X[order[min(2, pop_size - 1)]].copy()

        for i in range(pop_size):
            if algo_name == "PSO":
                w = 0.7
                r1, r2 = rng.random(dim), rng.random(dim)
                vel[i] = w * vel[i] + 1.5 * r1 * (pbest[i] - X[i]) + 1.5 * r2 * (gbest - X[i])
                cand = np.clip(X[i] + vel[i], lb, ub)
            elif algo_name == "GA":
                p1 = X[rng.integers(0, pop_size)]
                p2 = X[rng.integers(0, pop_size)]
                mask = rng.random(dim) < 0.5
                cand = np.where(mask, p1, p2)
                if rng.random() < 0.35:
                    cand = cand + rng.normal(0, 0.15, size=dim) * (ub - lb)
                cand = np.clip(cand, lb, ub)
            elif algo_name == "GWO":
                r1, r2 = rng.random(dim), rng.random(dim)
                X1 = alpha - (2 * a * r1 - a) * np.abs(2 * r2 * alpha - X[i])
                r1, r2 = rng.random(dim), rng.random(dim)
                X2 = beta - (2 * a * r1 - a) * np.abs(2 * r2 * beta - X[i])
                r1, r2 = rng.random(dim), rng.random(dim)
                X3 = delta - (2 * a * r1 - a) * np.abs(2 * r2 * delta - X[i])
                cand = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
            elif algo_name == "WOA":
                p_rand = rng.random()
                r = rng.random(dim)
                A = 2 * a * r - a
                C = 2 * rng.random(dim)
                if p_rand < 0.5:
                    if np.linalg.norm(A) < 1.0:
                        cand = gbest - A * np.abs(C * gbest - X[i])
                    else:
                        xr = X[rng.integers(0, pop_size)]
                        cand = xr - A * np.abs(C * xr - X[i])
                else:
                    l = rng.uniform(-1, 1)
                    cand = np.abs(gbest - X[i]) * np.exp(l) * np.cos(2 * np.pi * l) + gbest
                cand = np.clip(cand, lb, ub)
            elif algo_name == "HHO":
                E0 = rng.uniform(-1, 1)
                E = 2 * E0 * (1 - t / max_iter)
                if abs(E) >= 1.0:
                    xr = X[rng.integers(0, pop_size)]
                    cand = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    J = 2 * (1 - rng.random())
                    cand = (gbest - X[i]) - E * np.abs(J * gbest - X[i])
                cand = np.clip(cand, lb, ub)
            else:  # MPA
                CF = (1 - t / max_iter) ** (2 * t / max_iter)
                RB = rng.normal(0, 1, size=dim)
                if t <= max_iter // 2:
                    stepsize = RB * (gbest - RB * X[i])
                    cand = X[i] + 0.5 * rng.random(dim) * stepsize
                else:
                    stepsize = RB * (RB * gbest - X[i])
                    cand = gbest + 0.5 * CF * stepsize
                cand = np.clip(cand, lb, ub)

            f_c, info_c = objective_fn(decoder(cand))
            if f_c < fit[i]:
                X[i] = cand
                fit[i] = f_c
                infos[i] = info_c
                if f_c < pbest_fit[i]:
                    pbest[i] = cand.copy()
                    pbest_fit[i] = f_c
                if f_c < gbest_fit:
                    gbest = cand.copy()
                    gbest_fit = float(f_c)
                    gbest_info = dict(info_c)

    elapsed = time.perf_counter() - t0
    return {
        "algorithm": algo_name,
        "best_params": decoder(gbest),
        "best_fitness": gbest_fit,
        "val_acc": float(gbest_info.get("val_acc", 0.0)),
        "tuning_time_sec": round(elapsed, 2),
    }
