"""Paired interpolation plans shared by ResNet-8 evaluation and code generation."""
import hashlib
import numpy as np


def plan(method, n, rng, *, fused=True, emulator=False):
    """Return background indices (-1 for black), numerators and denominator."""
    if method not in ("ig", "shap"):
        raise ValueError(f"Unknown method {method!r}")
    if n not in ((4, 8, 16, 32) if emulator else (4, 8, 16)):
        raise ValueError("Hardware supports 4, 8 or 16 samples. 32 is emulator-only.")
    if method == "ig":
        den = max(16, n)
        return np.full(n, -1), np.arange(n, 0, -1) * (den // n), den
    ids = rng.choice(512, n, replace=False)
    alpha = rng.integers(0, 17, size=n)
    if fused:
        alpha[0] = 16
        order = np.argsort(-alpha, kind="stable")
        ids, alpha = ids[order], alpha[order]
    return ids, alpha, 16


def fingerprint(baselines, alpha):
    h = hashlib.sha256(np.asarray(baselines, dtype=np.int8).tobytes())
    h.update(np.asarray(alpha, dtype=np.uint8).tobytes())
    return h.hexdigest()
