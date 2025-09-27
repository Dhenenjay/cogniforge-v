# cogniforge-v

Python 3.11 project scaffolded with Poetry, preconfigured for reinforcement learning and simulation workloads.

## Requirements

- Python 3.11 (installed via `py` launcher)
- Visual C++ build tools and Windows 10 SDK (for `pybullet`)

## Setup

1. Copy the sample environment file and adjust secrets as needed:
   ```powershell
   Copy-Item .env.example .env
   ```
   ```bash
   cp .env.example .env
   ```
2. Select Python 3.11 for Poetry and install dependencies:
   ```powershell
   python -m poetry env use 3.11
   cmd /c run_poetry_install.bat --with dev
   ```
   ```bash
   poetry env use 3.11
   poetry install --with dev
   ```
3. (Optional) Enable git pre-commit hooks:
   ```bash
   poetry run pre-commit install
   ```

On Windows, the helper script above prepares the build toolchain so `pybullet` compiles correctly. On other platforms, use the `poetry` commands shown.

## Docker

The repository includes a CPU-focused image that installs PyBullet headless dependencies. Build and run the API with:

```bash
docker build -t cogniforge-v -f docker/Dockerfile .
docker run --rm -p 8000:8000 cogniforge-v
```

The container starts `uvicorn main:app` listening on port 8000. Override environment variables at runtime with `-e` flags to configure the service.

## Make Targets

| Target        | Description |
| ------------- | ----------- |
| `make install` | Install runtime dependencies (`run_poetry_install.bat` on Windows, Poetry otherwise). |
| `make dev`     | Install runtime + development dependencies. |
| `make run-api` | Launch the FastAPI app with `uvicorn --reload`. |
| `make fmt`     | Format the codebase with Ruff formatter and Black. |
| `make lint`    | Run Ruff static analysis. |

## Project Layout

```
cogniforge-v/
|-- .env.example
|-- .flake8
|-- .pre-commit-config.yaml
|-- Makefile
|-- README.md
|-- core/
|   |-- __init__.py
|   `-- config.py
|-- cogniforge_v/
|   |-- __init__.py
|   |-- agents.py
|   |-- api.py
|   |-- config.py
|   |-- server.py
|   `-- simulation.py
|-- docker/
|   `-- Dockerfile
|-- main.py
|-- poetry.lock
|-- pyproject.toml
`-- run_poetry_install.bat
```
