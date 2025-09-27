"""Reinforcement learning helpers."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Callable, Optional

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

DEFAULT_POLICY_KWARGS = {"net_arch": [64, 64]}
DEFAULT_THRESHOLD = 30.0
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_EPOCHS = 10


def _detect_default_timesteps() -> int:
    cpu_count = mp.cpu_count()
    if cpu_count >= 8:
        return 20_000
    if cpu_count >= 4:
        return 10_000
    return 5_000


def _ensure_vec_env(env) -> VecEnv:
    if isinstance(env, VecEnv):
        return env
    return DummyVecEnv([lambda: env])


def make_ppo(
    env,
    *,
    total_timesteps: Optional[int] = None,
    device: str = "auto",
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    policy_kwargs: Optional[dict] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_epochs: int = DEFAULT_N_EPOCHS,
    verbose: int = 0,
    **kwargs,
) -> tuple[PPO, int]:
    """Configure a small PPO agent with stable-baselines3."""

    env_vec = _ensure_vec_env(env)
    policy_kwargs = {**DEFAULT_POLICY_KWARGS, **(policy_kwargs or {})}
    timesteps = total_timesteps or _detect_default_timesteps()

    model = PPO(
        "MlpPolicy",
        env_vec,
        learning_rate=learning_rate,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        policy_kwargs=policy_kwargs,
        device=device,
        verbose=verbose,
        **kwargs,
    )

    return model, timesteps


def train_ppo(
    env,
    *,
    total_timesteps: Optional[int] = None,
    device: str = "auto",
    **kwargs,
) -> PPO:
    """Create and train a PPO agent using sensible defaults."""

    model, timesteps = make_ppo(env, total_timesteps=total_timesteps, device=device, **kwargs)
    model.learn(total_timesteps=timesteps)
    return model


def time_ppo_run(
    env_factory: Callable[[], gym.Env],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    train_kwargs: Optional[dict] = None,
) -> tuple[float, bool]:
    """Train PPO once and report duration along with fallback suggestion."""

    train_kwargs = train_kwargs or {}
    env = env_factory()
    start = time.perf_counter()
    try:
        train_ppo(env, **train_kwargs)
    finally:
        if hasattr(env, "close"):
            env.close()
    duration = time.perf_counter() - start
    return duration, duration > threshold
