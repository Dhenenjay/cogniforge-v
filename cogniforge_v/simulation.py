"""Utilities for driving lightweight Bullet simulations."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image


@dataclass(slots=True)
class SimulationSnapshot:
    steps: int
    elapsed_seconds: float
    image: Image.Image


@dataclass(slots=True)
class SimulationContext:
    connection_id: int
    body_ids: Sequence[int]

    def step(self, steps: int = 1) -> None:
        for _ in range(steps):
            p.stepSimulation()

    def capture(self, width: int = 128, height: int = 128) -> Image.Image:
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=[2, 2, 2],
            cameraTargetPosition=[0, 0, 0],
            cameraUpVector=[0, 0, 1],
        )
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=60.0, aspect=float(width) / float(height), nearVal=0.1, farVal=10.0
        )
        _, _, rgba_pixels, _, _ = p.getCameraImage(width, height, view_matrix, projection_matrix)
        rgba = np.reshape(rgba_pixels, (height, width, 4)).astype(np.uint8)
        return Image.fromarray(rgba[:, :, :3], mode="RGB")


@contextmanager
def pybullet_session(gui: bool = False) -> Iterator[SimulationContext]:
    connection = p.connect(p.GUI if gui else p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        plane_id = p.loadURDF("plane.urdf")
        cube_start = [0, 0, 1]
        cube_id = p.loadURDF("r2d2.urdf", cube_start)
        yield SimulationContext(connection_id=connection, body_ids=(plane_id, cube_id))
    finally:
        p.disconnect(connection)


def run_preview(steps: int = 60, gui: bool = False) -> SimulationSnapshot:
    start = time.perf_counter()
    with pybullet_session(gui=gui) as session:
        session.step(steps)
        image = session.capture()
    elapsed = time.perf_counter() - start
    return SimulationSnapshot(steps=steps, elapsed_seconds=elapsed, image=image)
