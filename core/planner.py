"""Lightweight language-to-behaviour planning helpers."""

from __future__ import annotations

import json
import re
from typing import List

_COLOR_OBJECT_PATTERN = re.compile(
    r"\b(red|blue|green|yellow|orange|purple|pink|white|black|gray|grey)\s+"
    r"(cube|block|sphere|ball|cylinder|platform|target|button)\b"
)

_ACTION_KEYWORDS = {
    "move": {"move", "go", "navigate", "approach"},
    "pick": {"pick", "grab", "lift"},
    "place": {"place", "drop", "set", "put", "stack"},
}


def _extract_targets(prompt: str) -> List[str]:
    matches = [f"{color}_{obj}" for color, obj in _COLOR_OBJECT_PATTERN.findall(prompt)]
    if matches:
        return matches

    # Fallback: look for standalone object names.
    objects = [
        word
        for word in re.findall(
            r"\b(cube|block|sphere|ball|cylinder|platform|target|button|table)\b", prompt
        )
    ]
    return objects if objects else []


def _contains(tokens: set[str], keywords: set[str]) -> bool:
    return bool(tokens & keywords)


def plan_to_behavior_tree(prompt: str) -> str:
    """Generate a simple behaviour tree (as JSON) from a natural-language prompt.

    The planner performs lightweight keyword extraction. It identifies colour-coded
    objects (e.g. "blue cube") and maps common action verbs to behaviour tree nodes.
    The resulting structure is returned as a JSON string, e.g.::

        '[{"type": "MoveTo", "object": "blue_cube"}, {"type": "Pick", "object": "blue_cube"}]'

    Parameters
    ----------
    prompt:
        Natural language instruction describing the high-level task.

    Returns
    -------
    str
        JSON-encoded list of behaviour tree nodes.
    """

    prompt_lower = prompt.lower()
    tokens = set(re.findall(r"\b\w+\b", prompt_lower))
    targets = _extract_targets(prompt_lower)

    if not targets:
        targets = ["workspace"]

    nodes: List[dict[str, str]] = []

    if _contains(tokens, _ACTION_KEYWORDS["move"]):
        for target in targets:
            nodes.append({"type": "MoveTo", "object": target})

    if _contains(tokens, _ACTION_KEYWORDS["pick"]):
        nodes.append({"type": "Pick", "object": targets[0]})

    if _contains(tokens, _ACTION_KEYWORDS["place"]):
        destination = targets[1] if len(targets) > 1 else "drop_zone"
        nodes.append({"type": "Place", "object": destination})

    if not nodes:
        nodes.append({"type": "Idle"})

    return json.dumps(nodes)
