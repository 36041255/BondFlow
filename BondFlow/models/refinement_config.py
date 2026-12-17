"""Lightweight inference settings shared by sampling and benchmark tests."""


def configured_sidechain_refine_steps(conf) -> int:
    """Return configured GD steps, preserving the standalone default of 100."""
    inference = getattr(conf, "inference", None)
    value = int(getattr(inference, "sidechain_refine_steps", 100))
    if value < 1:
        raise ValueError("inference.sidechain_refine_steps must be positive")
    return value
