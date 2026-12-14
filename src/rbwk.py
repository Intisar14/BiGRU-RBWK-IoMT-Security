"""Refined Black-winged Kite (RBWK) Metaheuristic Optimizer (Algorithm 2, Eqs. 25-36).

Combines:
1. Black-winged Kite attacking behavior (Eqs. 29-30)
2. Cauchy-mutated migration behavior (Eqs. 31-34)
3. Hybridization with Particle Swarm Optimization (PSO) velocity & inertia (Eq. 35)
4. Multi-population concurrent evolution to escape local optima (Eq. 36)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class RBWKResult:
    best_vector: np.ndarray
    best_params: Dict[str, float | int]
    best_fitness: float
    history: List[Dict[str, float | int | Dict[str, float | int]]]


class RBWKOptimizer:
    """Multi-population Refined Black-winged Kite (RBWK) hyperparameter optimizer."""

    def __init__(
        self,
        bounds: List[Tuple[float, float]],
        param_decoder: Callable[[np.ndarray], Dict[str, float | int]],
        pop_size: int = 8,
        num_populations: int = 2,
        max_iter: int = 6,
        p_attack: float = 0.9,
        w_max: float = 0.85,
        w_min: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.bounds = np.array(bounds, dtype=np.float64)
        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]
        self.dim = len(bounds)
        self.param_decoder = param_decoder
        self.pop_size = max(4, pop_size)
        self.num_populations = max(1, min(num_populations, self.pop_size // 2))
        self.max_iter = max(2, max_iter)
        self.p_attack = p_attack
        self.w_max = w_max
        self.w_min = w_min
        self.rng = np.random.default_rng(seed)

    def _clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.lb, self.ub)

    def _cauchy_step(self, size: int) -> np.ndarray:
        """One-dimensional standard Cauchy distribution C(0, 1) (Eq. 34), safely bounded."""
        u = self.rng.uniform(0.05, 0.95, size=size)
        c = np.tan(np.pi * (u - 0.5))
        return np.clip(c, -3.0, 3.0)

    def optimize(
        self, objective_fn: Callable[[Dict[str, float | int]], Tuple[float, Dict[str, float]]]
    ) -> RBWKResult:
        """Run RBWK optimization minimizing validation loss returned by objective_fn."""
        # Stage 1: Multi-population stochastic initialization (Eqs. 25-26)
        X = self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)
        V = np.zeros_like(X)
        fitness = np.full(self.pop_size, np.inf, dtype=np.float64)
        metrics_list: List[Dict[str, float]] = [{} for _ in range(self.pop_size)]

        for i in range(self.pop_size):
            params = self.param_decoder(X[i])
            fit, info = objective_fn(params)
            fitness[i] = fit
            metrics_list[i] = info

        pbest_X = X.copy()
        pbest_fit = fitness.copy()

        best_idx = int(np.argmin(fitness))
        gbest_X = X[best_idx].copy()
        gbest_fit = float(fitness[best_idx])
        gbest_info = dict(metrics_list[best_idx])

        # Partition population indices into sub-populations (multi-population scheme B)
        pop_groups = np.array_split(np.arange(self.pop_size), self.num_populations)

        history: List[Dict[str, float | int | Dict[str, float | int]]] = [
            {
                "iteration": 0,
                "best_loss": gbest_fit,
                "val_acc": float(gbest_info.get("val_acc", 0.0)),
                "params": self.param_decoder(gbest_X),
            }
        ]
        print(
            f"  [RBWK iter 0/{self.max_iter}] best_loss={gbest_fit:.4f}, val_acc={float(gbest_info.get('val_acc', 0.0))*100:.2f}%",
            flush=True,
        )

        # Main optimization loop (Algorithm 2)
        for t in range(1, self.max_iter + 1):
            n_decay = 0.05 * np.exp(-2.0 * (t / self.max_iter) ** 2)  # Eq. 30
            w = self.w_max - (self.w_max - self.w_min) * (t / self.max_iter)

            for group in pop_groups:
                # Sub-population leader L_t (Eqs. 27-28)
                group_best_local = group[int(np.argmin(fitness[group]))]
                leader_X = X[group_best_local].copy()

                for i in group:
                    # 1. Behavior of attacking (Eqs. 29-30)
                    r = float(self.rng.random())
                    if self.p_attack < r:
                        x_attack = X[i] + n_decay * (1.0 + np.sin(r)) * X[i]
                    else:
                        x_attack = X[i] + n_decay * (2.0 * r - 1.0) * X[i]
                    x_attack = self._clip(x_attack)

                    # 2. Behavior of migration + PSO hybridization + multi-population (Eqs. 31-36)
                    rand_peer = int(self.rng.choice(self.pop_size))
                    f_ri = fitness[rand_peer]
                    r1 = self.rng.random(self.dim)
                    r2 = self.rng.random(self.dim)

                    V[i] = (
                        w * V[i]
                        + 1.4 * r1 * (pbest_X[i] - X[i])
                        + 1.4 * r2 * (gbest_X - X[i])
                    )
                    v_bound = 0.25 * (self.ub - self.lb)
                    V[i] = np.clip(V[i], -v_bound, v_bound)

                    if fitness[i] < f_ri:
                        # Hybridized PSO + multi-population exploitation (Eqs. 35-36)
                        rand_mix = float(self.rng.random())
                        x_pso = w * x_attack + (1.0 - w) * (gbest_X + V[i])
                        x_multi = rand_mix * x_attack + (1.0 - rand_mix) * (
                            V[i] + (gbest_X - x_attack)
                        )
                        x_cand = 0.5 * (x_pso + x_multi)
                    else:
                        # Cauchy-mutated exploration toward leader (Eqs. 31-32, 36)
                        m_val = 2.0 * np.sin(float(self.rng.random()) + np.pi / 2.0)
                        c_step = self._cauchy_step(self.dim) * 0.15 * (self.ub - self.lb)
                        x_cand = x_attack + c_step * (leader_X - m_val * x_attack) / np.maximum(
                            np.abs(leader_X) + 1.0, 1.0
                        )

                    x_cand = self._clip(x_cand)
                    params_cand = self.param_decoder(x_cand)
                    fit_cand, info_cand = objective_fn(params_cand)

                    # Greedy selection & leader update
                    if fit_cand < fitness[i]:
                        X[i] = x_cand
                        fitness[i] = fit_cand
                        metrics_list[i] = info_cand
                        if fit_cand < pbest_fit[i]:
                            pbest_X[i] = x_cand.copy()
                            pbest_fit[i] = fit_cand
                        if fit_cand < gbest_fit:
                            gbest_X = x_cand.copy()
                            gbest_fit = float(fit_cand)
                            gbest_info = dict(info_cand)

            history.append(
                {
                    "iteration": t,
                    "best_loss": gbest_fit,
                    "val_acc": float(gbest_info.get("val_acc", 0.0)),
                    "params": self.param_decoder(gbest_X),
                }
            )
            print(
                f"  [RBWK iter {t}/{self.max_iter}] best_loss={gbest_fit:.4f}, val_acc={float(gbest_info.get('val_acc', 0.0))*100:.2f}%",
                flush=True,
            )

        return RBWKResult(
            best_vector=gbest_X,
            best_params=self.param_decoder(gbest_X),
            best_fitness=gbest_fit,
            history=history,
        )
