# Default ports if .env not present
API_PORT ?= 8000
UI_PORT  ?= 7860

# ---------- Local (no Docker) ----------
.PHONY: venv install install-gpu cli api ui test
venv:
	python -m venv .venv

install:
	. .venv/bin/activate && pip install -r requirements.txt

install-gpu:
	. .venv/bin/activate && pip install -r requirements.txt && pip install -r requirements-gpu.txt

cli:
	python cli.py --prompt "Hello from local!"

api:
	uvicorn api:app --host 0.0.0.0 --port $(API_PORT)

ui:
	python ui_gradio.py

test:
	pytest -q

# ---------- Docker CPU ----------
.PHONY: dc-build dc-up dc-down
dc-build:
	docker compose -f docker-compose.cpu.yml --env-file .env build

dc-up:
	docker compose -f docker-compose.cpu.yml --env-file .env up

dc-down:
	docker compose -f docker-compose.cpu.yml down

# ---------- Docker GPU ----------
.PHONY: dg-build dg-up dg-down
dg-build:
	docker compose -f docker-compose.gpu.yml --env-file .env build

dg-up:
	docker compose -f docker-compose.gpu.yml --env-file .env up

dg-down:
	docker compose -f docker-compose.gpu.yml down
