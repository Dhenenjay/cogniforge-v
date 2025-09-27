"""Basic vision helpers."""

from __future__ import annotations

import json
from textwrap import dedent
from typing import Callable, Iterable, Optional, Sequence

import numpy as np


class VisionError(RuntimeError):
    """Raised when the vision module cannot localize required features."""


def _to_rgb_array(rgb: np.ndarray | Iterable[Iterable[Iterable[float]]]) -> np.ndarray:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("RGB input must be an HxWx3/4 array")
    if array.shape[2] == 4:
        array = array[..., :3]
    return array.astype(np.uint8)


def compute_pixel_offset(
    rgb: np.ndarray | Iterable[Iterable[Iterable[float]]],
    bbox_color: Sequence[int] = (0, 0, 255),
    tolerance: int = 40,
) -> tuple[int, int]:
    """Locate the target colour and return (row, col) offset from image centre."""

    image = _to_rgb_array(rgb)
    target = np.asarray(bbox_color, dtype=np.int16)
    lower = np.clip(target - tolerance, 0, 255)
    upper = np.clip(target + tolerance, 0, 255)

    mask = np.all((image >= lower) & (image <= upper), axis=2)
    if not np.any(mask):
        raise VisionError("Target colour not found in image")

    coords = np.argwhere(mask)
    centroid = coords.mean(axis=0)
    center = np.array(image.shape[:2]) / 2.0
    offset = centroid - center
    return int(offset[0]), int(offset[1])


ASK_OFFSET_TEMPLATE = dedent(
    """\
    You receive an RGB image in base64 encoding.
    Identify the described object and return only pixel offsets.

    Image (base64): {base64_image}
    Instruction: {instruction}

    Respond with JSON only: {{"dx_px": float, "dy_px": float}}.
    """
)


def ask_gpt_for_offset(
    base64_image: str,
    instruction: str,
    responder: Optional[Callable[[str], str]] = None,
) -> dict[str, float]:
    """Prepare a GPT prompt and parse the JSON offset response."""

    prompt = ASK_OFFSET_TEMPLATE.format(
        base64_image=base64_image,
        instruction=instruction,
    )
    if responder is None:
        raise NotImplementedError("Provide a responder callable to query GPT")
    response = responder(prompt)
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as exc:
        raise VisionError("GPT response is not valid JSON") from exc
    if set(payload.keys()) != {"dx_px", "dy_px"}:
        raise VisionError("JSON must contain dx_px and dy_px")
    try:
        return {
            "dx_px": float(payload["dx_px"]),
            "dy_px": float(payload["dy_px"]),
        }
    except (TypeError, ValueError) as exc:
        raise VisionError("Pixel offsets must be numeric") from exc


def pixel_to_world(
    dx_px: float,
    dy_px: float,
    depth: float,
    fx: float,
    fy: float,
) -> tuple[float, float]:
    """Convert pixel offsets into metric offsets at the given depth."""

    depth_val = float(depth)
    if depth_val <= 0:
        raise ValueError("Depth must be positive")

    fx_val = float(fx)
    fy_val = float(fy)
    if abs(fx_val) < 1e-12 or abs(fy_val) < 1e-12:
        raise ValueError("Focal lengths must be non-zero")

    dx_val = float(dx_px)
    dy_val = float(dy_px)
    dx_m = depth_val * dx_val / fx_val
    dy_m = depth_val * dy_val / fy_val
    return dx_m, dy_m


def apply_micro_nudge(
    dx_m: float,
    dy_m: float,
    limit: float = 0.03,
) -> tuple[float, float]:
    """Clamp planar nudges to a safe radius for pre-grasp adjustments."""

    limit_val = float(limit)
    if limit_val <= 0:
        raise ValueError("limit must be positive")

    dx_val = float(dx_m)
    dy_val = float(dy_m)
    magnitude = float(np.hypot(dx_val, dy_val))
    if magnitude <= limit_val:
        return dx_val, dy_val

    scale = limit_val / magnitude
    return dx_val * scale, dy_val * scale
