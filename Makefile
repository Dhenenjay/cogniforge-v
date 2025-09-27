.PHONY: install dev run-api fmt lint

POETRY ?= python -m poetry
UVICORN ?= $(POETRY) run uvicorn
APP ?= cogniforge_v.api:app

ifeq ($(OS),Windows_NT)
INSTALL_CMD = cmd /c run_poetry_install.bat
DEV_INSTALL_CMD = cmd /c run_poetry_install.bat --with dev
else
INSTALL_CMD = $(POETRY) install
DEV_INSTALL_CMD = $(POETRY) install --with dev
endif

install:
	$(INSTALL_CMD)

dev:
	$(DEV_INSTALL_CMD)

run-api:
	$(UVICORN) $(APP) --host 0.0.0.0 --port 8000 --reload

fmt:
	$(POETRY) run ruff format .
	$(POETRY) run black .

lint:
	$(POETRY) run ruff check .