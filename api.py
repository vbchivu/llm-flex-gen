from contextlib import asynccontextmanager
from typing import Optional, Dict, Any
import os

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config_loader import load_config
from src.model_loader import load_model_and_tokenizer
from src.tokenizer_utils import apply_chat_template_if_any


class GenRequest(BaseModel):
    """
    Request body for /generate.
    All fields are optional overrides except `prompt`.
    """

    prompt: str = Field(..., min_length=1)
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    do_sample: Optional[bool] = None
    seed: Optional[int] = None


class GenResponse(BaseModel):
    """Response body for /generate."""

    text: str


CFG_PATH = "config.yaml"


def _env_true(key: str) -> bool:
    """Return True if env var is a truthy value (1/true/yes/on)."""
    v = os.getenv(key, "")
    return v.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model/tokenizer once at startup and keep them in app.state.
    This avoids repeated downloads and speeds up per-request latency.
    """
    cfg = load_config(CFG_PATH)
    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)

    app.state.cfg = cfg
    app.state.model = model
    app.state.tokenizer = tokenizer
    app.state.device = device
    app.state.dtype = dtype

    # You could log a concise startup banner here if desired.

    try:
        yield
    finally:
        # No hard teardown required; be defensive anyway.
        try:
            del app.state.model
            del app.state.tokenizer
        except Exception:
            pass


app = FastAPI(title="LLM Flex Gen API", version="0.1.0", lifespan=lifespan)


def _first_device(model):
    """
    Get the device of the first parameter. With device_map='auto', parameters
    may be sharded across devices; moving small input tensors to the first shard
    is typically sufficient.
    """
    return next(model.parameters()).device


def _apply_overrides(cfg: dict, req: GenRequest) -> dict:
    """
    Make a shallow copy of cfg and apply per-request overrides for generation/runtime.
    This pattern prevents mutating the global app.state.cfg.
    """
    cfg2 = {**cfg}
    cfg2["generation"] = {**cfg.get("generation", {})}
    cfg2["runtime"] = {**cfg.get("runtime", {})}

    if req.max_new_tokens is not None:
        cfg2["generation"]["max_new_tokens"] = int(req.max_new_tokens)
    if req.temperature is not None:
        cfg2["generation"]["temperature"] = float(req.temperature)
    if req.top_p is not None:
        cfg2["generation"]["top_p"] = float(req.top_p)
    if req.repetition_penalty is not None:
        cfg2["generation"]["repetition_penalty"] = float(req.repetition_penalty)
    if req.do_sample is not None:
        cfg2["generation"]["do_sample"] = bool(req.do_sample)
    if req.seed is not None:
        cfg2["runtime"]["seed"] = int(req.seed)
    return cfg2


def _set_seed(seed: int | None):
    """Deterministic-ish seeding across CPU and CUDA (if present)."""
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _maybe_cpu_stable_cfg(gen_cfg: Dict[str, Any], device: str) -> Dict[str, Any]:
    """
    Optional stability heuristic for small CPU models:
      If LLM_CPU_GREEDY_DEFAULT is truthy AND device=='cpu' AND the user did not
      explicitly set do_sample, default to greedy decoding (do_sample=False).
    This is non-disruptive by default (env-controlled).
    """
    if not _env_true("LLM_CPU_GREEDY_DEFAULT"):
        return gen_cfg
    cfg = dict(gen_cfg)  # shallow copy
    if device == "cpu" and "do_sample" not in cfg:
        cfg["do_sample"] = False
    return cfg


def _generate_continuation(
    model,
    tokenizer,
    text: str,
    gen_cfg: Dict[str, Any],
    *,
    allow_eos: bool = True,
    force_min_new_tokens: Optional[int] = None,
) -> str:
    """
    Core helper:
      - tokenize `text`
      - call model.generate(...)
      - decode ONLY the continuation (exclude the prompt to avoid echo)
    Supports optional fallback knobs:
      - allow_eos=False to reduce chance of immediate early-stop
      - force_min_new_tokens=N to avoid zero-token outputs
    """
    inputs = tokenizer(text, return_tensors="pt")
    dev = _first_device(model)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or eos

    kwargs = dict(
        **inputs,
        max_new_tokens=gen_cfg.get("max_new_tokens", 256),
        do_sample=gen_cfg.get("do_sample", True),
        temperature=gen_cfg.get("temperature", 0.7),
        top_p=gen_cfg.get("top_p", 0.9),
        repetition_penalty=gen_cfg.get("repetition_penalty", 1.1),
        pad_token_id=pad,
        use_cache=True,
        # attn_implementation="flash_attention_2",  # enable if supported
    )

    if force_min_new_tokens is not None and force_min_new_tokens > 0:
        kwargs["min_new_tokens"] = int(force_min_new_tokens)

    if allow_eos and eos is not None:
        kwargs["eos_token_id"] = eos

    with torch.inference_mode():
        out = model.generate(**kwargs)

    # Return ONLY new tokens beyond the input prompt length.
    input_len = inputs["input_ids"].shape[1]
    continuation_ids = out[0][input_len:]
    return tokenizer.decode(continuation_ids, skip_special_tokens=True).strip()


@app.post("/generate", response_model=GenResponse)
def generate(req: GenRequest):
    """
    One-shot text generation endpoint.

    Strategy (robust, but non-disruptive to API):
      1) Build text with chat template (if available & not disabled by env).
      2) Generate; if empty, retry with raw prompt (no template).
      3) If still empty, retry with min_new_tokens and without explicit EOS.
    """
    try:
        model = app.state.model
        tokenizer = app.state.tokenizer

        # Apply per-request overrides (generation & runtime)
        cfg = _apply_overrides(app.state.cfg, req)

        # Deterministic seeding (if provided)
        _set_seed(cfg["runtime"].get("seed"))

        # Optional CPU-stability heuristic (greedy on CPU unless overridden)
        device = app.state.device
        gen_cfg = _maybe_cpu_stable_cfg(cfg["generation"], device)

        # Attempt #1: with chat template (if any)
        text_chat = apply_chat_template_if_any(tokenizer, req.prompt)
        out = _generate_continuation(
            model, tokenizer, text_chat, gen_cfg=gen_cfg, allow_eos=True
        )
        if out:
            return GenResponse(text=out)

        # Attempt #2: raw prompt
        out = _generate_continuation(
            model, tokenizer, req.prompt, gen_cfg=gen_cfg, allow_eos=True
        )
        if out:
            return GenResponse(text=out)

        # Attempt #3: require some tokens & avoid explicit EOS
        out = _generate_continuation(
            model,
            tokenizer,
            req.prompt,
            gen_cfg=gen_cfg,
            allow_eos=False,
            force_min_new_tokens=max(8, int(gen_cfg.get("max_new_tokens", 256) * 0.03)),
        )
        if out:
            return GenResponse(text=out)

        # Last resort: return a helpful message instead of empty string
        return GenResponse(
            text="(No tokens generated. Try adjusting temperature/top_p or switch to a different model.)"
        )
    except Exception as e:
        # Surface the error clearly to callers
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    """
    Lightweight health probe with device and model metadata.
    Suitable for container healthchecks and load balancers.
    """
    return {
        "status": "ok",
        "device": app.state.device,
        "model": getattr(app.state.model.config, "_name_or_path", "unknown"),
    }
