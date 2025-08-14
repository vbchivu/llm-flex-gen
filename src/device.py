import torch


def pick_device(preference: str = "auto") -> str:
    """
    Decide which device string to use for inference.

    Returns
    -------
    str
        "cuda" when a CUDA device is available and allowed by `preference`,
        otherwise "cpu".

    Notes
    -----
    - We intentionally return only "cuda" or "cpu" to keep the rest of the code
        simple and consistent. If you later want to add Apple MPS or ROCm, add
        another branch *and* ensure the rest of the project understands that new
        device string.
    """
    # Normalize user input and constrain to known values
    preference = (preference or "auto").strip().lower()
    if preference not in {"auto", "gpu", "cpu"}:
        preference = "auto"  # fallback to sane default

    has_cuda = torch.cuda.is_available()

    if preference == "gpu":
        # User explicitly requested GPU; fall back to CPU if none is available.
        return "cuda" if has_cuda else "cpu"

    if preference == "cpu":
        # Force CPU even if a GPU exists (useful for debugging).
        return "cpu"

    # "auto": prefer GPU when available
    return "cuda" if has_cuda else "cpu"


def preferred_dtype(device: str):
    """
    Pick a numerics dtype appropriate for the selected device.

    Strategy
    --------
    - CUDA:
        - Prefer bfloat16 when supported (good quality/throughput trade-off).
        - Otherwise use float16.
    - CPU:
        - Use float32 for broad compatibility and correctness.

    Returns
    -------
    torch.dtype
    """
    if device == "cuda":
        # bf16 is available on Ampere+ and some environments; use when supported.
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    # CPU path
    return torch.float32


def maybe_enable_tf32(enable: bool):
    """
    Optionally enable TF32 (TensorFloat-32) on supported NVIDIA GPUs.

    TF32 can significantly increase throughput on Ampere+ architectures with
    minimal impact on quality for many inference workloads.

    Parameters
    ----------
    enable : bool
        Whether to turn TF32 on. Harmless on systems without CUDA; we guard
        accesses to CUDA backends and ignore any exceptions.
    """
    try:
        # Only set when CUDA is present and backends are accessible.
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = bool(enable)
            torch.backends.cudnn.allow_tf32 = bool(enable)
    except Exception:
        # Silently ignore if the runtime/backends don't support these flags.
        # This keeps the function safe across diverse environments.
        pass
