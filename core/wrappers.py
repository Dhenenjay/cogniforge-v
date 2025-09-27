"""Gymnasium wrappers for Cogniforge."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .simulator import RobotSimulator


class DeltaEEWrapper(gym.Wrapper):
    """Expose end-effector delta commands with action repetition."""

    def __init__(
        self,
        env: gym.Env,
        simulator: RobotSimulator,
        *,
        max_steps: int = 50,
        action_repeat: int = 10,
        delta_scale: float = 0.05,
    ) -> None:
        super().__init__(env)
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if action_repeat <= 0:
            raise ValueError("action_repeat must be positive")
        if delta_scale <= 0:
            raise ValueError("delta_scale must be positive")

        self.simulator = simulator
        self.max_steps = max_steps
        self.action_repeat = action_repeat
        self.delta_scale = float(delta_scale)

        self.step_count = 0
        self._last_obs: Optional[np.ndarray] = None

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        self.observation_space = env.observation_space

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        result = self.env.reset(seed=seed, options=options)
        if isinstance(result, tuple):
            obs, info = result
        else:
            obs, info = result, {}
        self.step_count = 0
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return self._last_obs, info

    def step(self, action: np.ndarray):
        self.step_count += 1
        delta = np.clip(action, -1.0, 1.0) * self.delta_scale

        pos, orn = self.simulator.ee_pose()
        target_pos = np.asarray(pos) + delta
        joint_targets = np.asarray(
            self.simulator.calculate_ik(target_pos.tolist(), orn), dtype=np.float32
        )

        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.action_repeat):
            step_result = self.env.step(joint_targets)
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
            else:
                obs, reward, done, info = step_result
                terminated = done
                truncated = False
            obs = np.asarray(obs, dtype=np.float32)
            total_reward += float(reward)
            self._last_obs = obs
            if terminated or truncated:
                break

        if self.step_count >= self.max_steps and not (terminated or truncated):
            truncated = True
            info = dict(info)
            info.setdefault("TimeLimit.truncated", True)

        if self._last_obs is None:
            raise RuntimeError("Observation missing after environment step")

        return self._last_obs, total_reward, terminated, truncated, info
