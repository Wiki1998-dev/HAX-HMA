"""Exercise the production planner without models or an RTL simulator."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "snax_cluster/sw/xai/resnet8_gemmx/data"))
from sampling import plan, fingerprint


@pytest.mark.parametrize("n", [4, 8, 16])
def test_ig_covers_path(n):
    ids, a, den = plan("ig", n, None)
    np.testing.assert_array_equal(a / den, np.arange(n, 0, -1) / n)
    assert np.all(ids == -1)


@pytest.mark.parametrize("n", [4, 8, 16])
def test_shap_pairs(n):
    for k in range(200):
        seed = 100 + k
        rng = np.random.default_rng(seed)
        ids = rng.choice(512, n, replace=False)
        alpha = rng.integers(0, 17, n)
        unforced = plan("shap", n, np.random.default_rng(seed), fused=False)
        np.testing.assert_array_equal(unforced[1], alpha)
        alpha[0] = 16
        order = np.argsort(-alpha, kind="stable")
        actual, a, den = plan("shap", n, np.random.default_rng(seed))
        assert den == a[0] == 16
        np.testing.assert_array_equal(actual, ids[order])
        np.testing.assert_array_equal(a, alpha[order])


@pytest.mark.parametrize("method,n", [("ig", 0), ("ig", 3), ("shap", 32), ("bad", 16)])
def test_invalid(method, n):
    with pytest.raises(ValueError):
        plan(method, n, None)


def test_manifest(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import review_experiments as review
    monkeypatch.setattr(review, "CACHE", str(tmp_path))
    monkeypatch.setattr(review, "cache_manifest", lambda n: "current")
    path = tmp_path / "r8_1.npz"
    for extra in ({}, {"manifest": "old"}):
        np.savez(path, x=1, **extra)
        with pytest.raises(ValueError, match="Stale"):
            review.read_cache("r8", 1)
    np.savez(path, x=1, manifest="current")
    assert review.read_cache("r8", 1) == {"x": 1}


def test_schedule_matches_evaluator(monkeypatch):
    pytest.importorskip("snax_utils")
    import resnet8_xai_sched as sched
    from types import SimpleNamespace
    model = SimpleNamespace(s_in=1., zp_in=0)
    image = np.zeros((32, 32, 3), np.uint8)
    bg = np.broadcast_to(np.arange(512)[:, None, None, None] % 123, (512, *image.shape))
    monkeypatch.setattr(sched.R, "load_model", lambda: model)
    monkeypatch.setattr(sched.X, "backward_weights", lambda m: None)
    monkeypatch.setattr(sched.X, "calibrate", lambda *args: None)
    monkeypatch.setattr(sched.RR, "load_image", lambda k: (image, 0))
    monkeypatch.setattr(sched.X, "cifar_train", lambda: bg)

    class Captured(Exception):
        pass

    def capture(*args):
        raise Captured(fingerprint(args[-3], args[-2]))

    monkeypatch.setattr(sched, "build", capture)
    for method in ("ig", "shap"):
        monkeypatch.setenv("R8X_METHOD", method)
        for n in (4, 8, 16):
            monkeypatch.setenv("R8X_N", str(n))
            for k in range(200):
                monkeypatch.setenv("R8_SAMPLE", str(k))
                expected = sched.X.baselines(method, model, np.random.default_rng(100 + k), n)
                with pytest.raises(Captured) as result:
                    sched.main()
                assert str(result.value) == fingerprint(*expected)
