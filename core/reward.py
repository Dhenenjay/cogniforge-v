"""Reward template utilities."""

from __future__ import annotations

import json
from typing import Any, Dict

PROMPT_TEMPLATE = (
    "Given this task description and variables (distance_to_target, grasp_success, "
    'collision_penalty), return only a JSON with floats for weights: {"dist": ?, '
    '"grasp": ?, "collision": ?}.'
)


def parse_weight_response(response: str) -> Dict[str, float]:
    """Parse a GPT response into weight floats."""

    weights = safely_parse_json_weights(response)

    expected_keys = {"dist", "grasp", "collision"}
    if set(weights.keys()) != expected_keys:
        raise ValueError("JSON must contain dist, grasp, and collision keys")

    return {key: float(weights[key]) for key in expected_keys}


def safely_parse_json_weights(
    raw: str,
    min_value: float = -10.0,
    max_value: float = 10.0,
) -> Dict[str, float]:
    """Parse a JSON string ensuring weight values stay within bounds."""

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Response is not valid JSON") from exc

    parsed: Dict[str, float] = {}
    for key, value in data.items():
        if not isinstance(value, (int, float)):
            raise ValueError(f"Weight '{key}' must be numeric")
        value_f = float(value)
        if not (min_value <= value_f <= max_value):
            raise ValueError(f"Weight '{key}' out of allowable range [{min_value}, {max_value}]")
        parsed[key] = value_f
    return parsed


def reward(
    state: Dict[str, Any],
    action: Dict[str, Any],
    next_state: Dict[str, Any],
    info: Dict[str, Any],
    w: Dict[str, float],
) -> float:
    """Compute the step reward using weighted terms.

    GPT: Before calling this function, prompt with `PROMPT_TEMPLATE`, parse the
    JSON via `parse_weight_response`, and populate `w` with floats only using the
    keys `dist`, `grasp`, and `collision`.
    """

    raise NotImplementedError
