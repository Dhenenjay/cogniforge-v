"""Application entrypoint for running with uvicorn."""

from cogniforge_v.api import app

__all__ = ["app"]

if __name__ == "__main__":  # pragma: no cover
    from cogniforge_v.server import run

    run()
