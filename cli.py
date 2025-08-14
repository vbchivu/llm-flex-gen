import argparse
import sys
from src.config_loader import load_config
from src.generator import generate_once, chat_loop


def parse_args():
    """
    CLI interface:
    - --prompt: single-shot generation
    - --chat: interactive loop
    - Overrides for generation/runtime parameters (optional)
    """
    ap = argparse.ArgumentParser(description="Flexible CPU/GPU LLM text generation")
    ap.add_argument("--prompt", type=str, help="Single-prompt generation")
    ap.add_argument("--chat", action="store_true", help="Interactive chat loop")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def _apply_overrides(cfg: dict, args) -> dict:
    """
    Apply CLI overrides onto the loaded config without mutating the original dicts.
    """
    cfg = {**cfg}
    cfg.setdefault("generation", {})
    cfg.setdefault("runtime", {})

    if args.max_new_tokens is not None:
        cfg["generation"]["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        cfg["generation"]["temperature"] = args.temperature
    if args.top_p is not None:
        cfg["generation"]["top_p"] = args.top_p
    if args.repetition_penalty is not None:
        cfg["generation"]["repetition_penalty"] = args.repetition_penalty
    if args.seed is not None:
        cfg["runtime"]["seed"] = args.seed
    return cfg


def main():
    """
    Entry point:
    - Loads config.yaml
    - Applies CLI overrides
    - Runs either chat loop or one-off generation
    - Ensures visible, newline-terminated output and meaningful exit codes
    """
    args = parse_args()

    try:
        cfg = load_config("config.yaml")
    except Exception as e:
        # Config problems are fatal; provide a clear message and non-zero exit
        sys.stderr.write(f"[config] {e}\n")
        sys.exit(2)

    cfg = _apply_overrides(cfg, args)

    try:
        if args.chat:
            # Interactive mode (handles its own I/O)
            chat_loop(cfg)
            return

        if args.prompt:
            # Single-shot generation
            text = generate_once(cfg, args.prompt)
            # Ensure we present something visible; strip to avoid odd trailing whitespace
            text = (text or "").strip()
            if not text:
                # generator.generate_once already tries multiple fallbacks,
                # but if a model still returns nothing, give a clear hint.
                text = "(No tokens generated. Try adjusting temperature/top_p or a different model.)"
            print(text)
            return

        # If neither --chat nor --prompt was provided, show a helpful hint.
        print("Provide --prompt or --chat. Try: python cli.py --prompt 'Hello!'")
    except KeyboardInterrupt:
        # Graceful Ctrl+C
        sys.stderr.write("\nInterrupted.\n")
        sys.exit(130)
    except Exception as e:
        # Any unexpected runtime errors (model loading, HF downloads, etc.)
        sys.stderr.write(f"[error] {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
