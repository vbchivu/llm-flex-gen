import os
from typing import Optional
from transformers import AutoTokenizer


def _env_true(key: str) -> bool:
    """
    Return True if env var is set to a truthy value.
    Accepted truthy values (case-insensitive): 1, true, yes, on.
    """
    val = os.getenv(key, "")
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(key: str) -> Optional[str]:
    v = os.getenv(key)
    return v if v is not None and v != "" else None


def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    """
    Load a fast tokenizer with sane defaults for generation.

    Behavior (non-disruptive defaults):
    - Prefer non-legacy behavior when supported to reduce LLaMA warnings; if the
        installed transformers version doesn't accept `legacy=...`, we fall back.
    - Ensure a PAD token exists (assign PAD=EOS if missing) to avoid generation warnings.
    - Allow forcing legacy behavior via env (optional):
        LLM_TOKENIZER_LEGACY=true|false  -> explicitly set legacy mode when supported.
        If unset, we keep the current try/except behavior.
    """
    # Optional override: force legacy mode (or not) when supported by transformers.
    legacy_env = _env_str("LLM_TOKENIZER_LEGACY")
    legacy_kwarg: dict = {}
    if legacy_env is not None:
        # Accept true/false only; any other content -> ignore to avoid surprises.
        legacy_flag = legacy_env.strip().lower()
        if legacy_flag in {"true", "1", "yes", "on"}:
            legacy_kwarg["legacy"] = True
        elif legacy_flag in {"false", "0", "no", "off"}:
            legacy_kwarg["legacy"] = False

    # Try to opt into the desired behavior (or default non-legacy) if supported.
    try:
        tok = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=trust_remote_code,
            **({"legacy": False} if "legacy" not in legacy_kwarg else legacy_kwarg),
        )
    except TypeError:
        # Older transformers versions won't accept `legacy=...`.
        tok = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=trust_remote_code,
        )

    # Many decoder-only models lack an explicit pad token; use EOS to keep batching stable.
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    return tok


def apply_chat_template_if_any(tokenizer, prompt: str) -> str:
    """
    Convert a user prompt into the exact text the model expects.

    If a chat template exists AND it's not disabled via env (LLM_DISABLE_CHAT_TEMPLATE),
    we render a minimal conversation with the user's message and ask the tokenizer
    to produce the proper string that the model was trained on.

    If disabled or unavailable, we return the raw prompt as-is.
    """
    if _env_true("LLM_DISABLE_CHAT_TEMPLATE"):
        return prompt

    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt
