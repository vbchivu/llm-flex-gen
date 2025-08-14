# LLM Flex Gen — CPU/GPU Flexible Text Generation

*(CLI • FastAPI • Gradio UI • Dockerized)*

A project for flexible Large Language Model inference that:

- Auto-detects CPU or GPU and loads the right setup.
- Supports **GPTQ** (via auto-gptq) and **HF** models with optional **bitsandbytes 4-bit** quantization.
- Gracefully falls back to a CPU-friendly model when GPU/GPU-extras aren’t available.
- Offers three interfaces: CLI, REST API (FastAPI), and web UI (Gradio).
- Runs locally or in Docker (CPU & GPU). Clean configuration, shared model cache, robust defaults.

## Interfaces

- **CLI** tool for single prompts or interactive chat.
- **FastAPI** REST API for programmatic use.
- **Gradio** web UI for quick demos.

Runs locally or in Docker (CPU & GPU-ready).

Includes tests, shared model caching, and clean configuration.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Local CPU](#local-cpu)
  - [Local GPU](#local-gpu)
- [Configuration](#configuration)
- [Running Locally](#running-locally)
- [Docker Usage](#docker-usage)
  - [CPU](#docker-cpu)
  - [GPU](#docker-gpu)
- [Makefile Shortcuts](#makefile-shortcuts)
- [Testing](#testing)
- [Model Notes](#model-notes)
- [Troubleshooting](#troubleshooting)
- [Performance Tips](#performance-tips)
- [Possible Next Steps](#possible-next-steps)
- [License](#license)

## Features

- Dynamic device detection (**auto**, **gpu**, **cpu**).
- Multiple model formats:
  - **GPTQ** for GPU efficiency.
  - **HF native models** with bitsandbytes quantization.
- Three interfaces: CLI, FastAPI API, and Gradio UI.
- Dockerized with CPU/GPU compose files and shared Hugging Face cache volume.
- Configurable via `config.yaml` + `.env`.
- Tests for smoke-checking generation.

## Project Structure

```
llm-flex-gen/
├─ README.md
├─ requirements.txt
├─ requirements-gpu.txt
├─ pyproject.toml
├─ .env.sample
├─ Makefile
├─ docker-compose.cpu.yml
├─ docker-compose.gpu.yml
├─ Dockerfile.cpu
├─ Dockerfile.gpu
├─ config.yaml
├─ cli.py
├─ api.py
├─ ui_gradio.py
├─ src/
│  ├─ __init__.py
│  ├─ device.py
│  ├─ config_loader.py
│  ├─ tokenizer_utils.py
│  ├─ model_loader.py
│  ├─ generator.py
│  └─ prompts/examples.txt
├─ tests/
│  ├─ __init__.py
│  └─ test_smoke.py
```

## Requirements

**Common:**

- Python 3.9–3.12
- git

**GPU (optional):**

- NVIDIA GPU with latest drivers
- CUDA runtime compatible with your PyTorch build
- Install `requirements-gpu.txt` extras

## Installation

### Local CPU

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Local GPU

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt
```

## Configuration

Create from sample:

```bash
cp .env.sample .env
```

## Running Locally

**CLI**

```bash
python cli.py --prompt "Explain relativity in simple terms."
```

**CLI interactive chat**

```bash
python cli.py --chat
```

**FastAPI**

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

- Health: `GET /health`
- Generate: `POST /generate` with JSON:

```json
{"prompt":"Hello!","max_new_tokens":64}
```

**Gradio**

```bash
python ui_gradio.py
```

Visit: [http://localhost:7860](http://localhost:7860)

## Docker Usage

### Docker CPU

```bash
docker compose -f docker-compose.cpu.yml --env-file .env up --build
```

- API: [http://localhost:8000](http://localhost:8000)
- UI: [http://localhost:7860](http://localhost:7860)

### Docker GPU

```bash
docker compose -f docker-compose.gpu.yml --env-file .env up --build
```

Requires NVIDIA container toolkit.

## Makefile Shortcuts

**Local:**

```bash
make venv install        # CPU deps
make install-gpu         # GPU deps
make cli                 # run CLI example
make api                 # run FastAPI
make ui                  # run Gradio
```

**Docker CPU:**

```bash
make dc-build
make dc-up
make dc-down
```

**Docker GPU:**

```bash
make dg-build
make dg-up
make dg-down
```

## Testing

```bash
pytest -q
```

Runs a minimal generation smoke test.

## Model Notes

- GPTQ default: `TheBloke/Llama-2-7B-Chat-GPTQ` (GPU only).
- HF + bitsandbytes for large models in smaller GPU memory.
- CPU fallback uses `TinyLlama/TinyLlama-1.1B-Chat-v1.0`.

## Troubleshooting

**OOM on GPU:**

- Reduce `max_new_tokens`.
- Use bitsandbytes quantization.
- Switch to smaller model.

**Slow on CPU:**

- Use TinyLlama fallback.
- Reduce generation length.

**auto-gptq not installed:**

```bash
pip install -r requirements-gpu.txt
```

## Performance Tips

- Enable `runtime.use_tf32: true` for Ampere+ GPUs.
- bfloat16 is auto-used if available.
- Try `attn_implementation="flash_attention_2"` if supported.
- Batch prompts for throughput.

## Possible Next Steps

- Streaming API: SSE/WebSocket `/generate/stream`.
- Auth & Rate Limiting for public APIs.
- Multi-model serving with hot-swap.
- Frontend integration (React/Next.js).
- Evaluation mode for prompt/response logging.
- Pre-commit hooks (black, ruff, isort).
- Kubernetes deployment (Helm charts).

## License

MIT
