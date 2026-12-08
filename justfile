set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list

setup:
    uv sync --locked
    uv run pre-commit install

lint:
    uv run ruff check
    uv run ruff format --check

format:
    uv run ruff format

typecheck:
    uv run mypy

test:
    uv run pytest -m "not integration" --cov

check: lint typecheck test

hooks:
    uv run pre-commit run --all-files

triage repo run-id:
    uv run cta triage {{repo}} {{run-id}}
