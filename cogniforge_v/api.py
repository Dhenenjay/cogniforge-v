"""FastAPI application wiring together the Cogniforge components."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agents import AgentFactory
from .config import settings
from .events import event_bus
from .execution import ExecuteConfig, execute_workflow
from .simulation import run_preview

app = FastAPI(
    title="Cogniforge V",
    version="0.1.0",
    description="Simulation and RL toolkit gateway",
)
_agent_factory = AgentFactory()


_LAST_CONFIG: dict[str, Any] | None = None
_LAST_RESULT: Dict[str, Any] | None = None


def _build_execute_response(result: Dict[str, Any]) -> ExecuteResponse:
    plan_nodes = result["plan"]["nodes"]
    optimization = result["optimization"]
    behavior_policy = result["behavior_cloning"]["policy"]
    vision_prompt = result["vision"]["prompt"]

    waypoint_count = len(optimization["initial_waypoints"])
    has_policy = bool(behavior_policy.get("init"))

    summary = {
        "plan_nodes": len(plan_nodes),
        "has_policy_init": has_policy,
        "waypoint_count": waypoint_count,
        "vision_prompt_chars": len(vision_prompt),
        "text": (
            f"Plan assembled with {len(plan_nodes)} nodes, {waypoint_count} waypoint seeds, "
            f"policy init={has_policy}."
        ),
    }

    code_prompt = result["codegen"]["prompt"]
    planning_prompt = result["expert"]["planning_prompt"]
    code_data_url = "data:text/plain;base64," + base64.b64encode(
        code_prompt.encode("utf-8")
    ).decode("ascii")
    planning_data_url = "data:text/plain;base64," + base64.b64encode(
        planning_prompt.encode("utf-8")
    ).decode("ascii")

    resources = {
        "code_prompt": code_data_url,
        "planning_prompt": planning_data_url,
        "code_prompt_preview": code_prompt[:200],
    }

    payload = dict(result)
    payload["summary"] = summary
    payload["resources"] = resources
    return ExecuteResponse(**payload)


HEARTBEAT_INTERVAL = 5.0


def _format_sse_event(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=True)}\n\n"


async def _event_generator(request: Request):
    history, queue = await event_bus.register()
    current_phase = "connected"
    loop = asyncio.get_running_loop()
    next_heartbeat = loop.time() + HEARTBEAT_INTERVAL
    try:
        yield _format_sse_event(
            {"phase": current_phase, "message": "SSE connection established.", "metrics": {}}
        )
        for event in history:
            if event.get("phase") and event.get("phase") != "heartbeat":
                current_phase = str(event["phase"])
            yield _format_sse_event(event)
            next_heartbeat = loop.time() + HEARTBEAT_INTERVAL
        while True:
            if await request.is_disconnected():
                break
            timeout = max(0.0, next_heartbeat - loop.time())
            try:
                event = await asyncio.wait_for(queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                heartbeat = {
                    "phase": current_phase,
                    "message": "heartbeat",
                    "metrics": {"type": "heartbeat"},
                }
                yield _format_sse_event(heartbeat)
                next_heartbeat = loop.time() + HEARTBEAT_INTERVAL
                continue
            except asyncio.CancelledError:
                break
            if event.get("phase") and event.get("phase") != "heartbeat":
                current_phase = str(event["phase"])
            yield _format_sse_event(event)
            next_heartbeat = loop.time() + HEARTBEAT_INTERVAL
    finally:
        await event_bus.unregister(queue)


class ExecuteRequest(BaseModel):
    task: str = Field(..., description="Natural-language task directive for the robot.")
    scene_summary: str = Field(..., description="Concise description of the current scene context.")
    observation_dim: Optional[int] = Field(
        None, ge=1, description="Observation dimension for the behaviour-cloning policy."
    )
    action_dim: Optional[int] = Field(
        None, ge=1, description="Action dimension for the behaviour-cloning policy."
    )
    initial_waypoints: Optional[List[List[float]]] = Field(
        None,
        description="Seed Cartesian waypoints in metres (list of [x, y, z]) for optimisation.",
    )
    waypoint_bounds: Optional[Dict[str, List[float]]] = Field(
        None,
        description="Optional bounds dict with 'lower' and 'upper' flattened waypoint limits.",
    )
    vision_frame_base64: Optional[str] = Field(
        None,
        description="Base64-encoded wrist RGB frame to embed in the vision prompt.",
    )
    vision_instruction: Optional[str] = Field(
        None,
        description="Instruction override for the wrist vision prompt.",
    )
    optimize_budget_iters: Optional[int] = Field(
        None, ge=1, description="Override for CMA-ES iteration budget."
    )
    optimize_popsize: Optional[int] = Field(
        None, ge=1, description="Override for CMA-ES population size."
    )


class ExecuteResponse(BaseModel):
    plan: Dict[str, Any]
    expert: Dict[str, Any]
    behavior_cloning: Dict[str, Any]
    optimization: Dict[str, Any]
    vision: Dict[str, Any]
    codegen: Dict[str, Any]
    summary: Dict[str, Any]
    resources: Dict[str, str]


@app.get("/health")
def health() -> JSONResponse:
    payload = {
        "status": "ok",
        "env_id": settings.env_id,
        "device": str(_agent_factory.device),
        "rollout_steps": settings.rollout_steps,
    }
    return JSONResponse(payload)


@app.get("/agent/suggest-learning-rate")
def suggest_learning_rate(base: float = Query(3e-4, gt=0.0)) -> JSONResponse:
    rate = _agent_factory.suggest_learning_rate(base=base)
    payload = {
        "learning_rate": rate,
        "env_id": _agent_factory.env_id,
        "device": str(_agent_factory.device),
    }
    return JSONResponse(payload)


@app.get("/simulation/preview")
def simulation_preview(
    steps: int = Query(default=None, gt=0), gui: bool = Query(default=False)
) -> JSONResponse:
    snapshot = run_preview(steps=steps or settings.rollout_steps, gui=gui)
    buffer = io.BytesIO()
    snapshot.image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    payload = {
        "steps": snapshot.steps,
        "elapsed_seconds": snapshot.elapsed_seconds,
        "preview_png_base64": encoded,
    }
    return JSONResponse(payload)


@app.post("/agent/report")
def agent_report(learning_rate: float | None = None) -> JSONResponse:
    _, report = _agent_factory.build_agent(learning_rate=learning_rate)
    payload = asdict(report)
    return JSONResponse(payload)


@app.get("/events")
async def events(request: Request) -> StreamingResponse:
    stream = _event_generator(request)
    headers = {"Cache-Control": "no-cache"}
    return StreamingResponse(stream, media_type="text/event-stream", headers=headers)


@app.post("/execute", response_model=ExecuteResponse)
def execute(request: ExecuteRequest) -> ExecuteResponse:
    global _LAST_CONFIG, _LAST_RESULT
    try:
        config = ExecuteConfig(
            task=request.task,
            scene_summary=request.scene_summary,
            observation_dim=request.observation_dim,
            action_dim=request.action_dim,
            initial_waypoints=request.initial_waypoints,
            waypoint_bounds=request.waypoint_bounds,
            vision_frame_base64=request.vision_frame_base64,
            vision_instruction=request.vision_instruction,
            optimize_budget_iters=request.optimize_budget_iters,
            optimize_popsize=request.optimize_popsize,
        )
        result = execute_workflow(config)
    except ValueError as exc:  # Input validation issues
        try:
            event_bus.emit({"phase": "error", "message": str(exc), "metrics": {}})
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _LAST_CONFIG = request.dict()
    _LAST_RESULT = result
    return _build_execute_response(result)


@app.post("/execute/rerun", response_model=ExecuteResponse)
def rerun_execute() -> ExecuteResponse:
    global _LAST_RESULT
    if _LAST_CONFIG is None:
        raise HTTPException(status_code=400, detail="No baseline execution available to rerun.")
    config = ExecuteConfig(**_LAST_CONFIG)
    try:
        result = execute_workflow(config)
    except ValueError as exc:
        try:
            event_bus.emit({"phase": "error", "message": str(exc), "metrics": {}})
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _LAST_RESULT = result
    return _build_execute_response(result)
