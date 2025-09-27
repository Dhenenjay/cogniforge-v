"""Uvicorn entry point for the Cogniforge API."""

from __future__ import annotations

import uvicorn

from .api import app


def run(host: str = "0.0.0.0", port: int = 8000) -> None:
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    run()
