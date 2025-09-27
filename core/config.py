"""Centralised configuration for Cogniforge V."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Load .env from project root if present, falling back to default search.
load_dotenv(_PROJECT_ROOT / ".env", override=False)
load_dotenv()


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    """Runtime configuration derived from environment variables."""

    env_id: str = os.getenv("COGNIFORGE_ENV", "CartPole-v1")
    model_path: Optional[str] = os.getenv("COGNIFORGE_MODEL_PATH")
    enable_gui: bool = _as_bool(os.getenv("COGNIFORGE_PYBULLET_GUI"))
    rollout_steps: int = int(os.getenv("COGNIFORGE_ROLLOUT_STEPS", "128"))
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")


settings = Settings()

__all__ = ["Settings", "settings"]
