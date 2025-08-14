import os
import sys
import torch
from transformers import TextIteratorStreamer
from threading import Thread
from typing import Optional, Dict, Any
from src.model_loader import load_model_and_tokenizer
from src.tokenizer_utils import apply_chat_template_if_any


def _env_true(key: str) -> bool:
    """Return True if env var is a truthy value (1/true/yes/on)."""
    val = os.getenv(key, "")
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _first_device(model):
    """
    Return the primary device where the (first shard of the) model lives.
    With device_map='auto', parameters may be sharded, but using the first
    parameter device is sufficient for moving small input tensors.
    """
    return next(model.parameters()).device


def _set_seed(seed: int | None):
    """
    Make generation (mostly) reproducible when a seed is provided.
    On CUDA machines, seed both CPU and CUDA RNGs.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _maybe_banner(model, tokenizer, device, context: str):
    """
    Print a one-line banner to stderr indicating the loaded model/tokenizer/device.
    Controlled by LLM_QUIET (default = show banner).
    """
    if _env_true("LLM_QUIET"):
        return
    try:
        name = getattr(model.config, "_name_or_path", "unknown")
        tclass = tokenizer.__class__.__name__
        sys.stderr.write(
            f"[llm] {context}: model='{name}' tokenizer='{tclass}' device='{device}'\n"
        )
    except Exception:
        pass


def _maybe_cpu_stable_cfg(gen_cfg: Dict[str, Any], device: str) -> Dict[str, Any]:
    """
    Optionally adapt generation defaults on CPU to be more stable for tiny models.

    Non-disruptive: only takes effect if LLM_CPU_GREEDY_DEFAULT is set (truthy).
    If enabled and device == "cpu" and user hasn't overridden do_sample explicitly,
    we set do_sample=False (greedy decoding). This typically reduces garbled output.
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
    Low-level helper that:
        - tokenizes `text`
        - runs model.generate(...)
        - returns ONLY the continuation (no prompt echo)

    Parameters
    ----------
    allow_eos : bool
        When False, we do NOT pass eos_token_id to reduce the chance of immediate stop.
    force_min_new_tokens : Optional[int]
        If provided, enforces a minimum number of new tokens. Helps avoid 0-token outputs.
    """
    inputs = tokenizer(text, return_tensors="pt")
    dev = _first_device(model)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or eos

    # Build kwargs from config with safe defaults
    kwargs = dict(
        **inputs,
        max_new_tokens=gen_cfg.get("max_new_tokens", 256),
        do_sample=gen_cfg.get("do_sample", True),
        temperature=gen_cfg.get("temperature", 0.7),
        top_p=gen_cfg.get("top_p", 0.9),
        repetition_penalty=gen_cfg.get("repetition_penalty", 1.1),
        pad_token_id=pad,
        use_cache=True,
        # attn_implementation="flash_attention_2",  # enable if supported in your env
    )

    # Optionally force some minimum continuation to avoid empty outputs.
    if force_min_new_tokens is not None and force_min_new_tokens > 0:
        kwargs["min_new_tokens"] = int(force_min_new_tokens)

    # Passing eos_token_id can cause immediate early-stop on some chat templates/models.
    # We allow turning it off during fallbacks.
    if allow_eos and eos is not None:
        kwargs["eos_token_id"] = eos

    with torch.inference_mode():
        out = model.generate(**kwargs)

    # Slice off the prompt so we keep ONLY the newly generated tokens.
    input_len = inputs["input_ids"].shape[1]
    continuation_ids = out[0][input_len:]
    return tokenizer.decode(continuation_ids, skip_special_tokens=True).strip()


def generate_once(cfg: dict, prompt: str) -> str:
    """
    One-shot generation helper for CLI and tests.
    Strategy:
        1) Try with chat template (when available).
        2) If empty, retry with raw prompt (no template).
        3) If empty again, retry with min_new_tokens>=8 and without explicit EOS.

    Notes
    -----
    - We also print a one-line banner (stderr) indicating the loaded model/device,
        unless LLM_QUIET is truthy.
    - If LLM_CPU_GREEDY_DEFAULT is truthy, we make CPU runs greedy by default
        unless the user explicitly set do_sample in the config (non-disruptive by default).
    """
    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    _maybe_banner(model, tokenizer, device, context="generate_once")

    runtime = cfg.get("runtime", {})
    gen_raw = cfg.get("generation", {})
    _set_seed(runtime.get("seed"))

    # Optionally stabilize small CPU models (only if LLM_CPU_GREEDY_DEFAULT=true)
    gen = _maybe_cpu_stable_cfg(gen_raw, device)

    # Attempt #1: chat template (if available)
    text_chat = apply_chat_template_if_any(tokenizer, prompt)
    out = _generate_continuation(
        model, tokenizer, text_chat, gen_cfg=gen, allow_eos=True
    )
    if out:
        return out

    # Attempt #2: raw prompt (no template)
    out = _generate_continuation(model, tokenizer, prompt, gen_cfg=gen, allow_eos=True)
    if out:
        return out

    # Attempt #3: be more insistent — require some tokens and avoid explicit EOS
    out = _generate_continuation(
        model,
        tokenizer,
        prompt,
        gen_cfg=gen,
        allow_eos=False,  # don't pass eos_token_id; reduces immediate stop risk
        force_min_new_tokens=max(
            8, int(gen.get("max_new_tokens", 256) * 0.03)
        ),  # at least ~3% or 8 tokens
    )
    if out:
        return out

    # As an absolute last resort, return a helpful message instead of an empty string.
    return "(No tokens generated. Try lowering repetition_penalty, increasing temperature, or using a different prompt.)"


def chat_loop(cfg: dict):
    """
    Minimal terminal chat loop with streaming output.
    - Uses tokenizer's chat template when available.
    - Stores the assistant's streamed response back into history so future turns
        have proper context.
    - If nothing is streamed (rare), does a quick non-streamed fallback.
    - Prints a one-line banner once (stderr) unless LLM_QUIET is truthy.
    """
    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    _maybe_banner(model, tokenizer, device, context="chat_loop")

    runtime = cfg.get("runtime", {})
    gen_raw = cfg.get("generation", {})
    _set_seed(runtime.get("seed"))

    # Optionally stabilize small CPU models (only if LLM_CPU_GREEDY_DEFAULT=true)
    gen = _maybe_cpu_stable_cfg(gen_raw, device)

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or eos

    print("Entering chat. Type 'exit' to quit.\n")
    history = []

    while True:
        try:
            user = input("You: ").strip()
        except EOFError:
            print()
            break

        if user.lower() in {"exit", "quit"}:
            break

        history.append({"role": "user", "content": user})

        # Build text for model: prefer chat template if available.
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )
        else:
            text = user  # fallback for non-chat models

        # Tokenize & move to device
        inputs = tokenizer(text, return_tensors="pt")
        dev = _first_device(model)
        inputs = {k: v.to(dev) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=gen.get("max_new_tokens", 256),
            do_sample=gen.get("do_sample", True),
            temperature=gen.get("temperature", 0.7),
            top_p=gen.get("top_p", 0.9),
            repetition_penalty=gen.get("repetition_penalty", 1.1),
            eos_token_id=eos,
            pad_token_id=pad,
            use_cache=True,
        )

        print("Assistant: ", end="", flush=True)

        # Stream and accumulate text so we can store it in history.
        assistant_text_chunks = []

        with torch.inference_mode():
            t = Thread(
                target=model.generate, kwargs={**gen_kwargs, "streamer": streamer}
            )
            t.start()
            for token in streamer:
                assistant_text_chunks.append(token)
                sys.stdout.write(token)
                sys.stdout.flush()
            t.join()

        assistant_text = "".join(assistant_text_chunks).strip()

        # If nothing streamed (rare), fall back to a non-streamed retry to produce something.
        if not assistant_text:
            fallback = _generate_continuation(
                model,
                tokenizer,
                (
                    user
                    if not (
                        hasattr(tokenizer, "chat_template") and tokenizer.chat_template
                    )
                    else text
                ),
                gen_cfg=gen,
                allow_eos=False,
                force_min_new_tokens=8,
            )
            if fallback:
                if assistant_text_chunks:
                    print()
                print(fallback)
                assistant_text = fallback
            else:
                if assistant_text_chunks:
                    print()
                print("(No tokens generated)")
        else:
            print()  # newline after assistant finishes when we had streamed tokens

        # Record assistant turn for future chat_template formatting
        history.append({"role": "assistant", "content": assistant_text})
