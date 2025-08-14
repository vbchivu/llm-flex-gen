from pathlib import Path
from typing import Any, Dict, Optional
import os
import yaml

# Optional .env support: load when available, do nothing otherwise
try:
    from dotenv import load_dotenv, find_dotenv  # type: ignore

    _HAS_DOTENV = True
except Exception:
    _HAS_DOTENV = False


def _env_str(key: str) -> Optional[str]:
    v = os.getenv(key)
    return v if v is not None and v != "" else None


def _env_bool(key: str) -> Optional[bool]:
    v = os.getenv(key)
    if v is None:
        return None
    v = v.strip().lower()
    return v in {"1", "true", "t", "yes", "y", "on"}


def _env_int(key: str) -> Optional[int]:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return None
    try:
        return int(v)
    except ValueError:
        return None


def _env_float(key: str) -> Optional[float]:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _apply_env_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Environment-driven overrides (all optional).
    Prefix chosen to be explicit and avoid collisions: LLM_*
    """
    cfg = {**cfg}
    cfg.setdefault("runtime", {})
    cfg.setdefault("model", {})
    cfg.setdefault("generation", {})

    # ---- runtime ----
    device_pref = _env_str("LLM_DEVICE_PREFERENCE")  # auto|gpu|cpu
    if device_pref:
        cfg["runtime"]["device_preference"] = device_pref

    seed = _env_int("LLM_SEED")
    if seed is not None:
        cfg["runtime"]["seed"] = seed

    use_tf32 = _env_bool("LLM_USE_TF32")
    if use_tf32 is not None:
        cfg["runtime"]["use_tf32"] = use_tf32

    # ---- model ----
    model_name = _env_str("LLM_MODEL_NAME")
    if model_name:
        cfg["model"]["name"] = model_name

    model_format = _env_str("LLM_MODEL_FORMAT")  # "gptq" | "hf"
    if model_format:
        cfg["model"]["format"] = model_format

    cpu_fallback = _env_str("LLM_CPU_FALLBACK_NAME")
    if cpu_fallback:
        cfg["model"]["cpu_fallback_name"] = cpu_fallback

    use_bnb = _env_bool("LLM_USE_BITSANDBYTES")
    if use_bnb is not None:
        cfg["model"]["use_bitsandbytes"] = use_bnb

    bnb_4bit = _env_bool("LLM_BNB_4BIT")
    if bnb_4bit is not None:
        cfg["model"]["bnb_4bit"] = bnb_4bit

    bnb_quant_type = _env_str("LLM_BNB_QUANT_TYPE")  # e.g., "nf4"
    if bnb_quant_type:
        cfg["model"]["bnb_4bit_quant_type"] = bnb_quant_type

    double_quant = _env_bool("LLM_DOUBLE_QUANT")
    if double_quant is not None:
        cfg["model"]["double_quant"] = double_quant

    # ---- generation ----
    max_new = _env_int("LLM_MAX_NEW_TOKENS")
    if max_new is not None:
        cfg["generation"]["max_new_tokens"] = max_new

    temperature = _env_float("LLM_TEMPERATURE")
    if temperature is not None:
        cfg["generation"]["temperature"] = temperature

    top_p = _env_float("LLM_TOP_P")
    if top_p is not None:
        cfg["generation"]["top_p"] = top_p

    rep = _env_float("LLM_REPETITION_PENALTY")
    if rep is not None:
        cfg["generation"]["repetition_penalty"] = rep

    do_sample = _env_bool("LLM_DO_SAMPLE")
    if do_sample is not None:
        cfg["generation"]["do_sample"] = do_sample

    return cfg


def _load_dotenv_if_present():
    """
    Load a local .env file into process env *if* python-dotenv is installed.
    - We do not fail if .env is missing.
    - We do not override existing real environment variables (override=False).
    - Search strategy: use dotenv's find_dotenv with cwd, else try './.env'.
    """
    if not _HAS_DOTENV:
        return
    # find_dotenv returns "" if not found
    env_path = find_dotenv(usecwd=True)
    if not env_path:
        # fallback: look for a .env next to the current working directory
        fallback = Path(".") / ".env"
        env_path = str(fallback.resolve()) if fallback.exists() else ""
    if env_path:
        load_dotenv(env_path, override=False)


def load_config(path: str) -> Dict[str, Any]:
    """
    Load YAML config, then apply environment variable overrides.
    - If python-dotenv is available, automatically load .env first (non-fatal).
    - Raises helpful errors for missing files or invalid YAML.
    """
    # Load .env (if available) before reading YAML so env overrides are ready.
    _load_dotenv_if_present()

    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p.resolve()}")

    try:
        text = p.read_text(encoding="utf-8")
    except Exception as e:
        raise ValueError(f"Failed to read config file {p.resolve()}: {e}") from e

    try:
        cfg = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config file {p.resolve()}: {e}") from e

    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Config root must be a mapping (dict-like), got {type(cfg).__name__} in {p.resolve()}"
        )

    # Apply environment overrides last
    cfg = _apply_env_overrides(cfg)
    return cfg
