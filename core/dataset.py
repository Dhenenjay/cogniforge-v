"""Dataset collection utilities."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

from .simulator import RobotSimulator

ArrayPair = Tuple[np.ndarray, np.ndarray]


def _flatten_state(state: dict) -> np.ndarray:
    joints = state["joint_positions"] + state["joint_velocities"]
    pose = state["tool_pose"]
    tool = list(pose["position"]) + list(pose["orientation"])
    return np.asarray(joints + tool, dtype=np.float32)


def _flatten_action(action: dict | None) -> np.ndarray | None:
    if action is None:
        return None
    action_type = action.get("type")
    if action_type == "JointControlArray":
        for key in ("targetPositions", "targetVelocities", "forces"):
            if key in action:
                return np.asarray(action[key], dtype=np.float32)
    return None


def collect_dataset(sim: RobotSimulator, expert: Callable[[RobotSimulator], None]) -> ArrayPair:
    """Run the expert once and build `(X, Y)` arrays of states and actions."""

    logs = sim.run_expert_and_record(expert)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for record in logs:
        action_vec = _flatten_action(record.get("action"))
        if action_vec is None:
            continue
        state_vec = _flatten_state(record["state"])
        states.append(state_vec)
        actions.append(action_vec)

    if not states:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
        )

    action_dim = actions[0].shape[0]
    if any(act.shape[0] != action_dim for act in actions):
        raise ValueError("Inconsistent action dimensions in expert log")

    X = np.stack(states)
    Y = np.stack(actions)
    return X, Y
