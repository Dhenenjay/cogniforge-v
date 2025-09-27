"""Policy rollout utilities."""

from __future__ import annotations

import io
from typing import Iterable, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch

DEFAULT_FPS = 30


def _to_numpy(action: torch.Tensor | np.ndarray | Iterable[float]) -> np.ndarray:
    if isinstance(action, torch.Tensor):
        return action.detach().cpu().numpy()
    if isinstance(action, np.ndarray):
        return action
    return np.asarray(list(action), dtype=np.float32)


def _policy_act(policy, obs: np.ndarray) -> np.ndarray:
    if hasattr(policy, "act"):
        act = policy.act(torch.as_tensor(obs, dtype=torch.float32))
        return _to_numpy(act)
    output = policy(torch.as_tensor(obs, dtype=torch.float32))
    return _to_numpy(output)


def _capture_frame(env) -> Optional[np.ndarray]:
    frame = None
    if hasattr(env, "render"):
        frame = env.render()
    if frame is None:
        return None
    frame_array = np.asarray(frame)
    if frame_array.ndim == 2:
        frame_array = np.repeat(frame_array[..., None], 3, axis=-1)
    return frame_array.astype(np.uint8)


def rollout_policy(
    policy,
    env,
    max_steps: int,
    action_repeat: int = 1,
    *,
    record: bool = False,
    fps: int = DEFAULT_FPS,
) -> Tuple[bool, Optional[bytes]]:
    """Roll out a policy in `env` and optionally return a GIF.``"""

    frames: list[np.ndarray] = []
    gif_bytes: Optional[bytes] = None

    reset_result = env.reset()
    if isinstance(reset_result, tuple) and len(reset_result) == 2:
        obs, info = reset_result
    else:
        obs = reset_result
        info = {}

    obs = np.asarray(obs, dtype=np.float32)
    success = bool(info.get("success") or info.get("is_success", False))

    if record:
        frame = _capture_frame(env)
        if frame is not None:
            frames.append(frame)

    for step in range(max_steps):
        action = _policy_act(policy, obs)
        for _ in range(action_repeat):
            step_result = env.step(action)
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
            else:
                obs, reward, done, info = step_result
                terminated = done
                truncated = False
            obs = np.asarray(obs, dtype=np.float32)
            if record:
                frame = _capture_frame(env)
                if frame is not None:
                    frames.append(frame)
            step_success = info.get("success") or info.get("is_success")
            if step_success:
                success = True
            if terminated or truncated:
                break
        if terminated or truncated:
            break

    if record and frames:
        buffer = io.BytesIO()
        imageio.mimsave(buffer, frames, format="GIF", fps=fps)
        gif_bytes = buffer.getvalue()

    return success, gif_bytes
