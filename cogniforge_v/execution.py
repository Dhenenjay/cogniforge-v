from __future__ import annotations

import json
from dataclasses import dataclass
from textwrap import dedent
from typing import Any, Dict, List, Optional, Sequence

from core.planner import plan_to_behavior_tree
from core.prompting import gen_expert_prompt, gen_expert_script
from core.simulator import (
    DEFAULT_FX,
    DEFAULT_FY,
    DEFAULT_GUIDANCE_INSTRUCTION,
    WRIST_CAMERA_FAR,
    WRIST_CAMERA_FOV,
    WRIST_CAMERA_HEIGHT,
    WRIST_CAMERA_NEAR,
    WRIST_CAMERA_OFFSET,
    WRIST_CAMERA_WIDTH,
    WRIST_TARGET_OFFSET,
)
from core.vision import ASK_OFFSET_TEMPLATE

from .events import event_bus


_DEFAULT_WAYPOINTS: List[List[float]] = [
    [0.5, 0.0, 0.35],
    [0.5, 0.0, 0.20],
    [0.5, 0.0, 0.05],
]
_DEFAULT_TARGET = [0.5, 0.0, 0.02]


@dataclass(slots=True)
class ExecuteConfig:
    task: str
    scene_summary: str
    observation_dim: Optional[int] = None
    action_dim: Optional[int] = None
    initial_waypoints: Optional[List[Sequence[float]]] = None
    waypoint_bounds: Optional[Dict[str, Sequence[float]]] = None
    vision_frame_base64: Optional[str] = None
    vision_instruction: Optional[str] = None
    optimize_budget_iters: Optional[int] = None
    optimize_popsize: Optional[int] = None


def _emit_event(phase: str, message: str, metrics: Optional[Dict[str, Any]] = None) -> None:
    """Helper to broadcast workflow phase updates via the event bus."""
    payload = {
        "phase": phase,
        "message": message,
        "metrics": metrics or {},
    }
    try:
        event_bus.emit(payload)
    except Exception:
        # Event broadcasting must never break the main workflow.
        pass


def execute_workflow(config: ExecuteConfig) -> Dict[str, Any]:
    """Run the high-level orchestration pipeline and return step artefacts."""

    _emit_event(
        "start",
        "Starting orchestration pipeline.",
        {
            "task_length": len(config.task),
            "has_initial_waypoints": int(bool(config.initial_waypoints)),
        },
    )

    plan_json = plan_to_behavior_tree(config.task)
    plan_nodes = json.loads(plan_json)
    _emit_event(
        "plan",
        "Generated behaviour tree plan.",
        {"nodes": len(plan_nodes)},
    )

    expert_prompt = gen_expert_prompt(config.task, config.scene_summary)
    expert_script_prompt = gen_expert_script(config.task, config.scene_summary)
    _emit_event(
        "expert",
        "Prepared expert prompting templates.",
        {
            "planning_prompt_chars": len(expert_prompt),
            "code_prompt_chars": len(expert_script_prompt),
        },
    )

    waypoints = _normalize_waypoints(config.initial_waypoints)
    lower, upper = _normalize_bounds(config.waypoint_bounds, len(waypoints))
    _emit_event(
        "waypoints",
        "Normalised waypoint seeds and bounds.",
        {"count": len(waypoints)},
    )

    behavior_cloning = _build_bc_spec(config)
    _emit_event(
        "behavior_cloning",
        "Configured behaviour cloning specification.",
        {
            "policy_defined": int(
                config.observation_dim is not None and config.action_dim is not None
            ),
        },
    )

    optimization = _build_optimize_spec(config, waypoints, lower, upper)
    _emit_event(
        "optimization",
        "Prepared CMA-ES optimisation settings.",
        {
            "waypoints": len(waypoints),
            "budget_iters": optimization["hyperparameters"]["budget_iters"],
            "popsize": optimization["hyperparameters"]["popsize"],
        },
    )

    vision = _build_vision_spec(config)
    _emit_event(
        "vision",
        "Constructed wrist-camera vision prompt.",
        {"prompt_chars": len(vision["prompt"])},
    )

    codegen = _build_codegen_spec(
        config,
        plan_nodes,
        expert_prompt,
        expert_script_prompt,
        behavior_cloning,
        optimization,
        vision,
    )
    _emit_event(
        "codegen",
        "Assembled code-generation brief.",
        {"prompt_chars": len(codegen["prompt"])},
    )

    result = {
        "plan": {
            "task": config.task,
            "scene_summary": config.scene_summary,
            "nodes": plan_nodes,
            "as_json": plan_json,
        },
        "expert": {
            "planning_prompt": expert_prompt,
            "codex_prompt": expert_script_prompt,
        },
        "behavior_cloning": behavior_cloning,
        "optimization": optimization,
        "vision": vision,
        "codegen": codegen,
    }
    _emit_event(
        "complete",
        "Workflow artefacts ready.",
        {"sections": len(result)},
    )
    return result


def _normalize_waypoints(raw: Optional[List[Sequence[float]]]) -> List[List[float]]:
    if not raw:
        return [point.copy() for point in _DEFAULT_WAYPOINTS]
    normalized: List[List[float]] = []
    for idx, point in enumerate(raw):
        coords = list(point)
        if len(coords) != 3:
            raise ValueError(f"Waypoint {idx} must contain exactly three coordinates")
        normalized.append([float(val) for val in coords])
    return normalized


def _normalize_bounds(
    bounds: Optional[Dict[str, Sequence[float]]], waypoint_count: int
) -> tuple[List[float], List[float]]:
    expected_len = waypoint_count * 3
    if bounds is None:
        lower = []
        upper = []
        for _ in range(waypoint_count):
            lower.extend([0.3, -0.3, 0.0])
            upper.extend([0.7, 0.3, 0.6])
        return lower, upper

    lower_raw = bounds.get("lower")
    upper_raw = bounds.get("upper")
    if lower_raw is None or upper_raw is None:
        raise ValueError("waypoint_bounds must contain both 'lower' and 'upper' entries")

    lower = [float(val) for val in lower_raw]
    upper = [float(val) for val in upper_raw]

    if len(lower) != len(upper):
        raise ValueError("Lower and upper bounds must have matching lengths")
    if len(lower) != expected_len:
        raise ValueError(
            "Bounds length must match flattened waypoint dimension "
            f"({expected_len} for {waypoint_count} waypoints)"
        )
    return lower, upper


def _build_bc_spec(config: ExecuteConfig) -> Dict[str, Any]:
    policy_init: Dict[str, Any]
    if config.observation_dim and config.action_dim:
        policy_init = {
            "class": "core.policy.SimplePolicy",
            "init": {
                "obs_dim": config.observation_dim,
                "act_dim": config.action_dim,
            },
            "sample_code": (
                "from core.policy import SimplePolicy\n"
                f"policy = SimplePolicy({config.observation_dim}, {config.action_dim})"
            ),
        }
    else:
        policy_init = {
            "class": "core.policy.SimplePolicy",
            "init": None,
            "note": "Provide observation_dim and action_dim to instantiate the policy.",
        }

    return {
        "dataset_collection": {
            "function": "core.dataset.collect_dataset",
            "usage": "X, Y = collect_dataset(sim, expert_callable)",
            "requires": "expert_callable must follow def expert(sim): ... signature",
        },
        "training": {
            "function": "core.training.fit_bc",
            "defaults": {"epochs": 20, "batch": 128, "lr": 1e-3},
            "progress_stream": "core.training.sse_progress_callback(send)",
        },
        "policy": policy_init,
    }


def _build_optimize_spec(
    config: ExecuteConfig,
    waypoints: List[List[float]],
    lower: List[float],
    upper: List[float],
) -> Dict[str, Any]:
    budget = config.optimize_budget_iters or 40
    popsize = config.optimize_popsize or 12

    return {
        "initial_waypoints": waypoints,
        "bounds": {"lower": lower, "upper": upper},
        "hyperparameters": {
            "budget_iters": budget,
            "popsize": popsize,
            "sigma": 0.1,
        },
        "cost_function": {
            "function": "core.optim.trajectory_cost",
            "target": _DEFAULT_TARGET,
            "notes": "Construct partial function with simulator instance before calling opt.",
        },
        "api": {
            "cma": "core.optim.optimize_waypoints_cma",
            "refit": "core.optim.optimize_and_refit_bc",
        },
    }


def _build_vision_spec(config: ExecuteConfig) -> Dict[str, Any]:
    instruction = config.vision_instruction or DEFAULT_GUIDANCE_INSTRUCTION
    base64_image = config.vision_frame_base64 or "<provide wrist RGB frame as base64>"
    prompt = ASK_OFFSET_TEMPLATE.format(base64_image=base64_image, instruction=instruction).strip()

    prompt_preview = prompt if len(prompt) <= 240 else f"{prompt[:240]}..."

    return {
        "instruction": instruction,
        "prompt": prompt,
        "prompt_preview": prompt_preview,
        "post_process": {
            "pixel_to_world": {
                "fx": DEFAULT_FX,
                "fy": DEFAULT_FY,
                "module": "core.vision.pixel_to_world",
            },
            "micro_nudge": {
                "limit": 0.03,
                "module": "core.vision.apply_micro_nudge",
            },
        },
        "camera_defaults": {
            "width": WRIST_CAMERA_WIDTH,
            "height": WRIST_CAMERA_HEIGHT,
            "fov": WRIST_CAMERA_FOV,
            "near": WRIST_CAMERA_NEAR,
            "far": WRIST_CAMERA_FAR,
            "camera_offset": WRIST_CAMERA_OFFSET,
            "target_offset": WRIST_TARGET_OFFSET,
        },
    }


def _build_codegen_spec(
    config: ExecuteConfig,
    plan_nodes: List[Dict[str, Any]],
    expert_prompt: str,
    expert_script_prompt: str,
    behavior_cloning: Dict[str, Any],
    optimization: Dict[str, Any],
    vision: Dict[str, Any],
) -> Dict[str, Any]:
    plan_json = json.dumps(plan_nodes, indent=2)
    bc_hint = (
        behavior_cloning["policy"].get("sample_code") or "policy = SimplePolicy(obs_dim, act_dim)"
    )

    prompt = dedent(
        f"""
        You are Codex. Assemble a Python module that executes the full Cogniforge robotics
        workflow for the task: {config.task!r}.

        Behaviour tree (JSON):
        {plan_json}

        Use these helper prompts to obtain expert guidance:
        - Planning prompt:
        {expert_prompt}
        - Expert code prompt:
        {expert_script_prompt}

        Requirements:
          1. Request expert code via the provided prompts and evaluate it to obtain
             `expert_plan(sim)`.
          2. Instantiate a simulator (RobotSimulator) and collect demonstrations with
             `collect_dataset(sim, expert_plan)`.
          3. Build a policy using `{bc_hint}` and train it via `fit_bc` using the defaults.
          4. Define `cost_fn = lambda W: trajectory_cost(sim, W, target={_DEFAULT_TARGET})` and
             call `optimize_waypoints_cma` with the supplied hyperparameters
             (budget_iters={optimization['hyperparameters']['budget_iters']},
             popsize={optimization['hyperparameters']['popsize']}).
          5. After optimisation, run the wrist-camera vision loop using the prompt below and
             convert offsets with `pixel_to_world` + `apply_micro_nudge` before executing
             `sim.close_gripper(guidance=True)`.
          6. Produce a clean `main()` that ties everything together and guards execution with
             `if __name__ == "__main__"`.
          7. Emit a single module at `generated/pick_place.py` that imports `RobotSimulator`,
             spawns the scene, calls `run_pick_place(waypoints=W*, vision=True)`, and guards
             execution with `if __name__ == "__main__"`.

        Wrist vision prompt:
        {vision['prompt_preview']}
        """
    ).strip()

    return {
        "objective": (
            "Generate cohesive automation code across planning, BC, optimisation, and vision."
        ),
        "prompt": prompt,
    }
