"""Prompt-generation helpers for expert planners."""

from __future__ import annotations

from textwrap import dedent

HELPER_SUMMARY = dedent(
    """
    Available helpers:
      - calculate_ik(position, orientation?) -> joint list
      - move_through_waypoints(waypoints, steps_per_segment=60, action_repeat=4) -> joints
      - open_gripper(target=0.04) / close_gripper(target=0.0)
    """
)

DEFAULT_GUIDELINES = dedent(
    """
    - Rely on the provided helpers instead of writing raw joint loops.
    - Prefer Cartesian waypoints and let the simulator handle IK.
    - Keep outputs precise; avoid reprinting helper descriptions.
    """
)


def gen_expert_prompt(prompt: str, scene_summary: str) -> str:
    """Build a system prompt for an expert planner given the task and scene."""

    return dedent(
        f"""
        You are an expert robotics planner operating a PyBullet-based simulator.

        Scene Summary:
        {scene_summary.strip()}

        Task:
        {prompt.strip()}

        {HELPER_SUMMARY.strip()}

        Guidance:
        {DEFAULT_GUIDELINES.strip()}

        Produce a concise, actionable plan leveraging the helpers above.
        """
    ).strip()


EXPERT_SCRIPT_REQUIREMENTS = dedent(
    """
    - Emit valid Python code only.
    - Define `def expert_plan(sim):` as the entrypoint.
    - Declare a waypoint list `W = [(x, y, z), ...]` in metres.
    - Declare an approach vector `approach = (ax, ay, az)`.
    - Use the helpers: `sim.calculate_ik`, `sim.move_through_waypoints`,
      `sim.open_gripper`, `sim.close_gripper`.
    - Avoid placeholder values; choose concrete floats.
    """
)


def gen_expert_script(prompt: str, scene_summary: str) -> str:
    """Build a Codex prompt that requests a full expert script."""

    return dedent(
        f"""
        You are Codex, an expert robotics programmer writing Python for the
        Cogniforge simulator. The helper API is available via the `sim` object.

        Scene Summary:
        {scene_summary.strip()}

        Task:
        {prompt.strip()}

        Helper Reference:
        {HELPER_SUMMARY.strip()}

        Requirements:
        {EXPERT_SCRIPT_REQUIREMENTS.strip()}

        Provide only the Python source code.
        """
    ).strip()
