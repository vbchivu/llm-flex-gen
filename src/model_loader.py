import importlib
import warnings
from typing import Tuple
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from src.device import pick_device, preferred_dtype, maybe_enable_tf32
from src.tokenizer_utils import load_tokenizer


def _have_pkg(pkg: str) -> bool:
    """Return True iff a Python package/module is importable (without importing it)."""
    return importlib.util.find_spec(pkg) is not None


def _load_hf_with_safe_device_map(name: str, **kwargs):
    """
    Load an HF Causal LM and gracefully handle the common error:
    "Using a device_map ... requires accelerate".

    If we see that error AND a device_map was provided, we retry without device_map.
    This keeps CPU-only installs (requirements.txt) working without adding accelerate.
    """
    try:
        return AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError as e:
        msg = str(e)
        if "requires `accelerate`" in msg and "device_map" in kwargs:
            # Retry without device_map; this is safe for CPU-only flows.
            kw2 = dict(kwargs)
            kw2.pop("device_map", None)
            warnings.warn(
                "accelerate not installed; reloading model without device_map "
                "(CPU-safe fallback)."
            )
            return AutoModelForCausalLM.from_pretrained(name, **kw2)
        raise


def load_model_and_tokenizer(cfg: dict):
    """
    Decide CPU/GPU, GPTQ vs HF/bitsandbytes, and load model + tokenizer accordingly.

    Key behaviors (unchanged, but clarified):
    - If cfg requests GPTQ but we’re on CPU or auto-gptq is missing, fall back to
        a CPU-friendly HF model (no crash).
    - On CUDA, we may use device_map='auto' (which requires accelerate).
        On CPU, we AVOID device_map to keep requirements.txt minimal.
    - If bitsandbytes is requested but not installed, load full precision with a warning.
    """
    runtime = cfg.get("runtime", {})
    model_cfg = cfg.get("model", {})
    device_pref = runtime.get("device_preference", "auto")

    device = pick_device(device_pref)
    dtype = preferred_dtype(device)
    maybe_enable_tf32(runtime.get("use_tf32", True))

    name = model_cfg.get("name")
    fmt = (model_cfg.get("format", "hf") or "hf").lower()
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    cpu_fallback_name = model_cfg.get(
        "cpu_fallback_name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )

    # --- Normalize obviously incompatible combinations up-front -----------------
    # If 'hf' format points to a GPTQ repo, switch to CPU fallback to avoid loader mismatch.
    if fmt != "gptq" and isinstance(name, str) and "gptq" in name.lower():
        warnings.warn(
            f"Configured format='hf' but model name looks GPTQ ('{name}'). "
            f"Falling back to CPU-friendly HF model '{cpu_fallback_name}'."
        )
        name = cpu_fallback_name
        fmt = "hf"

    # If GPTQ requested but no CUDA, fall back to CPU-friendly HF model.
    if device == "cpu" and fmt == "gptq":
        warnings.warn(
            "GPTQ selected but no GPU detected; falling back to CPU-friendly HF model "
            f"'{cpu_fallback_name}'."
        )
        name = cpu_fallback_name
        fmt = "hf"

    # --- Tokenizer works for both branches -------------------------------------
    tokenizer = load_tokenizer(name, trust_remote_code=trust_remote_code)

    # --- GPTQ branch (CUDA-only, requires auto-gptq) ---------------------------
    if fmt == "gptq":
        if device != "cuda":
            raise RuntimeError(
                "GPTQ requires a CUDA GPU. Switch to 'hf' or enable a GPU."
            )
        if not _have_pkg("auto_gptq"):
            warnings.warn(
                "auto-gptq is not installed but a GPTQ model was requested. "
                f"Falling back to CPU-friendly HF model '{cpu_fallback_name}'. "
                "Install GPU extras (requirements-gpu.txt) to enable GPTQ."
            )
            name = cpu_fallback_name
            fmt = "hf"
        else:
            from auto_gptq import AutoGPTQForCausalLM

            model = AutoGPTQForCausalLM.from_quantized(
                name,
                device_map="auto",  # OK on CUDA; accelerate usually present in GPU envs
                trust_remote_code=trust_remote_code,
                use_safetensors=True,
                use_triton=False,  # set True only if you've built triton kernels
            )
            model.eval()
            return model, tokenizer, device, dtype

    # --- HF branch (optionally bitsandbytes on CUDA) ---------------------------
    use_bnb = bool(model_cfg.get("use_bitsandbytes", False))
    quant_4bit = bool(model_cfg.get("bnb_4bit", True))
    quant_type = model_cfg.get(
        "bnb_4bit_quant_type", model_cfg.get("bnb_quant_type", "nf4")
    )
    double_quant = bool(model_cfg.get("double_quant", True))

    # Build kwargs. IMPORTANT: avoid device_map on CPU to prevent accelerate requirement.
    kwargs = dict(
        trust_remote_code=trust_remote_code,
    )

    if device == "cuda":
        kwargs["torch_dtype"] = dtype
        kwargs["device_map"] = (
            "auto"  # allowed on CUDA; requires accelerate (typical in GPU envs)
        )

        if use_bnb:
            if not _have_pkg("bitsandbytes"):
                warnings.warn(
                    "bitsandbytes requested but not installed; loading full precision."
                )
            else:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=quant_4bit,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=double_quant,
                    bnb_4bit_quant_type=quant_type,
                )
                kwargs["quantization_config"] = quantization_config
    else:
        # CPU path: use float32; DO NOT set device_map to avoid needing accelerate.
        kwargs["torch_dtype"] = torch.float32

    # Load the HF model with a safety net in case device_map slipped in without accelerate.
    model = _load_hf_with_safe_device_map(name, **kwargs)
    model.eval()
    return model, tokenizer, device, dtype
