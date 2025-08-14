import os
import sys
from typing import Optional, Dict, Any

import gradio as gr
import torch

from src.config_loader import load_config
from src.model_loader import load_model_and_tokenizer
from src.tokenizer_utils import apply_chat_template_if_any

CFG_PATH = "config.yaml"

# ---- App-level model/tokenizer load (once) ------------------------------------
# Doing this at import time keeps the UI snappy; first run downloads weights.
_cfg = load_config(CFG_PATH)
_model, _tokenizer, _device, _dtype = load_model_and_tokenizer(_cfg)


# ---- Small helpers (consistent with generator.py / api.py) --------------------
def _env_true(key: str) -> bool:
    """Return True if env var is a truthy value (1/true/yes/on)."""
    v = os.getenv(key, "")
    return v.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _first_device(model):
    """
    Return the primary device where the (first shard of the) model lives.
    With device_map='auto', parameters may be sharded, but using the first
    parameter device is sufficient for moving small input tensors.
    """
    return next(model.parameters()).device


def _set_seed(seed: Optional[int]):
    """
    Make generation (mostly) reproducible when a seed is provided.
    On CUDA machines, seed both CPU and CUDA RNGs.
    """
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
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
        do_sample=bool(gen_cfg.get("do_sample", True)),
        temperature=float(gen_cfg.get("temperature", 0.7)),
        top_p=float(gen_cfg.get("top_p", 0.9)),
        repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.1)),
        pad_token_id=pad,
        use_cache=True,
        # attn_implementation="flash_attention_2",  # enable if supported in your env
    )

    if force_min_new_tokens is not None and force_min_new_tokens > 0:
        kwargs["min_new_tokens"] = int(force_min_new_tokens)

    if allow_eos and eos is not None:
        kwargs["eos_token_id"] = eos

    with torch.inference_mode():
        out = model.generate(**kwargs)

    # Decode ONLY the new tokens beyond the input prompt length.
    input_len = inputs["input_ids"].shape[1]
    continuation_ids = out[0][input_len:]
    return tokenizer.decode(continuation_ids, skip_special_tokens=True).strip()


# ---- Gradio callback ----------------------------------------------------------
def generate_fn(
    prompt, max_new_tokens, temperature, top_p, repetition_penalty, do_sample, seed
):
    """
    Gradio-side generation:
        - Build a per-call cfg overlay from the app-level cfg and UI inputs
        - Apply optional CPU-stability heuristic (env-controlled)
        - Try robust generation (template → raw → min_new_tokens & no EOS)
        - Return a string suitable for the textbox
    """
    if not prompt or not str(prompt).strip():
        return ""

    # Build a per-call cfg overlay
    cfg = {**_cfg}
    cfg["generation"] = {**_cfg.get("generation", {})}
    cfg["runtime"] = {**_cfg.get("runtime", {})}

    # Apply UI overrides if present
    if max_new_tokens:
        cfg["generation"]["max_new_tokens"] = int(max_new_tokens)
    if temperature is not None:
        cfg["generation"]["temperature"] = float(temperature)
    if top_p is not None:
        cfg["generation"]["top_p"] = float(top_p)
    if repetition_penalty is not None:
        cfg["generation"]["repetition_penalty"] = float(repetition_penalty)
    if do_sample is not None:
        cfg["generation"]["do_sample"] = bool(do_sample)
    if seed is not None:
        cfg["runtime"]["seed"] = int(seed)

    # Seeding for reproducibility
    _set_seed(cfg["runtime"].get("seed"))

    # Optional stability tweak for tiny CPU models
    gen_cfg = _maybe_cpu_stable_cfg(cfg["generation"], _device)

    # Attempt #1: with chat template (if any)
    text_chat = apply_chat_template_if_any(_tokenizer, prompt)
    out = _generate_continuation(
        _model, _tokenizer, text_chat, gen_cfg=gen_cfg, allow_eos=True
    )
    if out:
        return out

    # Attempt #2: raw prompt
    out = _generate_continuation(
        _model, _tokenizer, prompt, gen_cfg=gen_cfg, allow_eos=True
    )
    if out:
        return out

    # Attempt #3: require some tokens & avoid explicit EOS
    out = _generate_continuation(
        _model,
        _tokenizer,
        prompt,
        gen_cfg=gen_cfg,
        allow_eos=False,
        force_min_new_tokens=max(8, int(gen_cfg.get("max_new_tokens", 256) * 0.03)),
    )
    if out:
        return out

    # Last resort: show a helpful message rather than returning an empty string
    return "(No tokens generated. Try adjusting temperature/top_p or switch to a different model.)"


# Optional: one-line startup banner (stderr) so it's obvious which model/device loaded.
try:
    model_name = getattr(_model.config, "_name_or_path", "unknown")
    tok_name = _tokenizer.__class__.__name__
    sys.stderr.write(
        f"[ui] model='{model_name}' tokenizer='{tok_name}' device='{_device}'\n"
    )
except Exception:
    pass


# ---- Gradio UI (unchanged API) -----------------------------------------------
with gr.Blocks(title="LLM Flex Gen") as demo:
    gr.Markdown("## LLM Flex Gen — CPU/GPU Flexible Text Generation")

    with gr.Row():
        prompt = gr.Textbox(label="Prompt", lines=6, placeholder="Ask me anything…")
    with gr.Row():
        max_new_tokens = gr.Slider(16, 1024, value=256, step=1, label="Max new tokens")
    with gr.Row():
        temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="Temperature")
        top_p = gr.Slider(0.0, 1.0, value=0.9, step=0.01, label="Top-p")
        repetition_penalty = gr.Slider(
            1.0, 2.0, value=1.1, step=0.01, label="Repetition penalty"
        )
    with gr.Row():
        do_sample = gr.Checkbox(value=True, label="Do sample")
        seed = gr.Number(value=42, precision=0, label="Seed (optional)")

    generate_btn = gr.Button("Generate")
    output = gr.Textbox(label="Output", lines=12)

    generate_btn.click(
        fn=generate_fn,
        inputs=[
            prompt,
            max_new_tokens,
            temperature,
            top_p,
            repetition_penalty,
            do_sample,
            seed,
        ],
        outputs=output,
        api_name="generate",  # enables /@generate for easy local calling
    )

if __name__ == "__main__":
    # Expose on all interfaces; keep default port; queue disabled for simplicity.
    demo.launch(server_name="0.0.0.0", server_port=7860)
