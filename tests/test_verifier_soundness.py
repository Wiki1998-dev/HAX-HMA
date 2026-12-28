"""Ground-truth tests for the robustness verifier.

Every verdict is compared with brute-force enumeration of the perturbation
region using an independent, vectorised forward pass. The property that
matters most: ROBUST must never be reported when a counterexample exists.
"""

import itertools

import numpy as np
import pytest

from src.xai.formal import qvip_verifier
from src.xai.formal.quantization import QuantConfig, quantize_uniform
from src.xai.formal.qvip_verifier import (
    QNN,
    VerifyResult,
    compute_max_robustness_radius,
    verify_quantization_safety,
    verify_robustness,
)

INT8 = QuantConfig(signed=True, total_bits=8, frac_bits=0)


def _norm_ok(delta: np.ndarray, radius: int, norm: str) -> np.ndarray:
    if norm == "linf":
        return np.abs(delta).max(axis=-1) <= radius
    if norm == "l1":
        return np.abs(delta).sum(axis=-1) <= radius
    return (delta ** 2).sum(axis=-1) <= radius ** 2


def _predict(net: QNN, pts: np.ndarray) -> np.ndarray:
    """Independent batch forward: accumulate, floor-rescale, clip, argmax."""
    h, frac = pts.astype(np.int64), net.config_in.frac_bits
    lo, hi = net.config_out.clamp_lb, net.config_out.clamp_ub
    for i, (W, b) in enumerate(zip(net.weights, net.biases)):
        acc = h @ W.T.astype(np.int64) + b.astype(np.int64) * 2 ** frac
        scale = 2.0 ** (net.config_out.frac_bits - frac - net.config_w.frac_bits)
        h = np.floor(acc * scale).astype(np.int64)
        if i < len(net.weights) - 1:
            h = np.maximum(h, 0)
        h, frac = np.clip(h, lo, hi), net.config_out.frac_bits
    return h.argmax(axis=1)


def _truly_robust(net: QNN, x: np.ndarray, cls: int, radius: int, norm: str = "linf") -> bool:
    lo, hi = net.config_in.clamp_lb, net.config_in.clamp_ub
    axes = [range(max(lo, v - radius), min(hi, v + radius) + 1) for v in x.tolist()]
    pts = np.array(list(itertools.product(*axes)), dtype=np.int64)
    pts = pts[_norm_ok(pts - x, radius, norm)]
    return bool((_predict(net, pts) == cls).all())


def _random_net(rng, dims, wmax, cfg=INT8, bmax=10) -> QNN:
    return QNN(
        weights=[rng.integers(-wmax, wmax + 1, (o, i)).astype(np.int32)
                 for i, o in zip(dims, dims[1:])],
        biases=[rng.integers(-bmax, bmax + 1, o).astype(np.int32) for o in dims[1:]],
        config_in=cfg, config_w=cfg, config_out=cfg,
    )


@pytest.fixture(params=["enumerate", "solver"])
def backend(request, monkeypatch):
    """Run each check through exhaustive enumeration and through the ILP."""
    if request.param == "solver":
        monkeypatch.setattr(qvip_verifier, "MAX_ENUM_POINTS", 0, raising=True)
    return request.param


@pytest.mark.parametrize("dims", [(3, 3), (3, 4, 3), (3, 4, 3, 3)])
@pytest.mark.parametrize("wmax", [2, 8])
@pytest.mark.parametrize("norm", ["linf", "l1", "l2"])
def test_verdict_matches_brute_force(backend, dims, wmax, norm):
    rng = np.random.default_rng([len(dims), wmax])
    for _ in range(25):
        net = _random_net(rng, dims, wmax)
        x = rng.integers(-20, 21, dims[0]).astype(np.int32)
        radius = int(rng.integers(0, 5))
        cls = net.classify(x)
        rep = verify_robustness(net, x, cls, radius, norm=norm)
        truth = _truly_robust(net, x, cls, radius, norm)
        if rep.result is VerifyResult.ROBUST:
            assert truth, "claimed a proof although a counterexample exists"
        elif rep.result is VerifyResult.NOT_ROBUST:
            cex = rep.counterexample
            assert _norm_ok(cex - x, radius, norm), "counterexample outside the ball"
            assert net.classify(cex) == rep.adversarial_class != cls
        else:
            # Only l2 is over-approximated by the solver.
            assert backend == "solver" and norm == "l2"


def test_fractional_bits_match_brute_force(backend):
    cfg = QuantConfig(signed=True, total_bits=8, frac_bits=3)
    rng = np.random.default_rng(5)
    for _ in range(40):
        net = _random_net(rng, (3, 4, 3), 12, cfg)
        x = rng.integers(-20, 21, 3).astype(np.int32)
        cls = net.classify(x)
        rep = verify_robustness(net, x, cls, 3)
        assert (rep.result is VerifyResult.ROBUST) == _truly_robust(net, x, cls, 3)


def test_saturated_logits_are_not_proved_from_unclamped_bounds():
    """Both logits saturate at 127, the tie goes to class 0."""
    net = QNN([np.eye(2, dtype=np.int32)], [np.array([200, 300], np.int32)], INT8, INT8, INT8)
    x = np.zeros(2, dtype=np.int32)
    assert net.classify(x) == 0
    assert verify_robustness(net, x, 1, 0).result is VerifyResult.NOT_ROBUST


def test_solver_limit_reports_unknown(monkeypatch):
    """No verdict from the solver must never turn into a proof."""
    from types import SimpleNamespace
    monkeypatch.setattr(qvip_verifier, "MAX_ENUM_POINTS", 0)
    monkeypatch.setattr(qvip_verifier, "milp", lambda *a, **k: SimpleNamespace(status=1, x=None))
    net = QNN([np.eye(2, dtype=np.int32)], [np.zeros(2, np.int32)], INT8, INT8, INT8)
    rep = verify_robustness(net, np.array([5, 0], np.int32), 0, 10)
    assert rep.result is VerifyResult.UNKNOWN


def test_invalid_arguments_rejected():
    net = QNN([np.eye(2, dtype=np.int32)], [np.zeros(2, np.int32)], INT8, INT8, INT8)
    x = np.array([5, 0], np.int32)
    with pytest.raises(ValueError):
        verify_robustness(net, x, 0, 1, norm="l3")
    with pytest.raises(ValueError):
        verify_robustness(net, x, 0, -1)


def test_max_radius_is_exact():
    """Class 0 wins while x0 - r >= x1 + r (ties go to class 0): r = 5 for 10 vs 0."""
    net = QNN([np.eye(2, dtype=np.int32)], [np.zeros(2, np.int32)], INT8, INT8, INT8)
    assert compute_max_robustness_radius(net, np.array([10, 0], np.int32), 0, 30)[0] == 5


def test_quantized_forward_tracks_float_model():
    """With 4 fractional bits the QNN must follow the float network."""
    cfg = QuantConfig(signed=True, total_bits=8, frac_bits=4)
    rng = np.random.default_rng(0)
    agree = 0
    for _ in range(300):
        W = [rng.normal(0, .5, (6, 4)), rng.normal(0, .5, (3, 6))]
        b = [rng.normal(0, .5, 6), rng.normal(0, .5, 3)]
        x = rng.normal(0, 2, 4)
        rep = verify_quantization_safety(W, b, x, cfg, cfg, cfg, radius=0)
        agree += rep.result is VerifyResult.ROBUST
    assert agree / 300 > 0.9
