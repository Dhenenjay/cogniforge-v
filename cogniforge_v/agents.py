"""Agents and optimization helpers built on Stable-Baselines3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cma
import numpy as np
import torch
from gymnasium import Env, make
from stable_baselines3 import PPO

from .config import settings


@dataclass(slots=True)
class AgentReport:
    env_id: str
    policy: str
    device: str
    learning_rate: float


class AgentFactory:
    """Factory for creating PPO agents with light-weight CMA suggestions."""

    def __init__(self, env_id: str | None = None) -> None:
        self.env_id = env_id or settings.env_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def suggest_learning_rate(self, base: float = 3e-4) -> float:
        log_base = np.log(base)
        es = cma.CMAEvolutionStrategy([log_base], 0.5, {"maxiter": 1, "popsize": 3})
        solutions = es.ask()
        suggestion = solutions[0][0]
        es.tell(solutions, [0.0 for _ in solutions])
        es.stop()
        return float(np.exp(suggestion))

    def build_agent(
        self, learning_rate: Optional[float] = None, **kwargs: Dict
    ) -> tuple[PPO, AgentReport]:
        lr = learning_rate or self.suggest_learning_rate()
        env: Env = make(self.env_id)
        try:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=lr,
                device=self.device,
                verbose=0,
                **kwargs,
            )
        finally:
            env.close()
        report = AgentReport(
            env_id=self.env_id,
            policy="MlpPolicy",
            device=str(self.device),
            learning_rate=lr,
        )
        return model, report
