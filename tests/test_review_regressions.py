"""Regression tests for defects found in the repository review."""

import shutil
import subprocess

import numpy as np
import pytest

from src.xai.benchmark.cycle_model import estimate_gradcam_cycles, head_is_linear
from src.xai.benchmark.model_runners import RUNNER_FACTORIES, build_runner
from src.xai.benchmark.models import MODEL_CATALOG
from src.xai.formal.quantization import (
    dequantize_symmetric,
    quantization_error,
    quantization_error_bound,
    quantize_symmetric,
)
from src.xai.gradcam.gradcam_reference import faithfulness_score
from src.xai.symbolic.rule_extractor import extract_rules
from src.xai.symbolic.rule_to_c import _format_threshold_int, export_to_c_header


@pytest.mark.parametrize("bits", [2, 4, 8, 12, 16, 24])
def test_quantize_symmetric_wider_than_int8(bits):
    x = np.linspace(-1.0, 1.0, 101)
    q, scale = quantize_symmetric(x, bits)
    assert q.max() == 2 ** (bits - 1) - 1
    assert np.abs(dequantize_symmetric(q, scale) - x).max() <= scale / 2 + 1e-12
    assert quantization_error(x, bits).max() <= quantization_error_bound(x, bits) + 1e-12


@pytest.mark.parametrize("bits", [1, 33])
def test_quantize_symmetric_rejects_bad_width(bits):
    with pytest.raises(ValueError):
        quantize_symmetric(np.ones(3), bits)


def test_fixed_point_threshold_is_exact():
    """For integer X, X <= T must equal X / scale <= t, also for t < 0."""
    for t in np.random.default_rng(1).uniform(-2, 2, 2000):
        T = _format_threshold_int(t)
        X = np.arange(T - 3, T + 4)
        np.testing.assert_array_equal(X <= T, X / 1024 <= t)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
@pytest.mark.parametrize("style", ["inline", "table"])
def test_generated_c_matches_python_at_thresholds(tmp_path, style):
    """A coarse scale puts many inputs right at the split points."""
    scale, rng = 16, np.random.default_rng(3)
    X = rng.uniform(-1, 1, (400, 3))
    rules = extract_rules(X, np.ones(3), lambda a: (a[:, 0] + a[:, 1] > a[:, 2]).astype(int))
    Xi = rng.integers(-scale, scale + 1, (500, 3))
    (tmp_path / "r.h").write_text(export_to_c_header(rules, style=style, scale=scale))
    rows = ",".join("{%d,%d,%d}" % tuple(r) for r in Xi)
    (tmp_path / "m.c").write_text(
        '#include <stdio.h>\n#include "r.h"\n'
        f"static const int32_t X[][3]={{{rows}}};\n"
        f'int main(void){{for(int i=0;i<{len(Xi)};i++)printf("%d\\n",(int)symbolic_predict(X[i]));}}\n')
    subprocess.run(["cc", "-Wall", "-Werror", "-o", "m", "m.c"], cwd=tmp_path, check=True)
    out = subprocess.run([str(tmp_path / "m")], capture_output=True, text=True, check=True).stdout
    np.testing.assert_array_equal(np.array(out.split(), int), rules.predict_batch(Xi / scale))


def test_deletion_of_less_than_one_pixel_deletes_nothing():
    erased = []

    def forward(x, **_):
        erased.append(int((x == 0).sum()))
        return np.array([[x.sum()]]), None

    img = np.ones((1, 3, 3, 1))
    scores = faithfulness_score(forward, img, np.arange(9.0).reshape(3, 3), 0, [0.1, 0.29, 0.5])
    assert erased == [0, 0, 2, 4]
    assert "top_29pct_deleted" in scores


def test_faithfulness_rejects_map_of_wrong_size():
    with pytest.raises(ValueError):
        faithfulness_score(lambda x, **_: (np.zeros((1, 1)), None),
                           np.ones((1, 8, 8, 1)), np.ones((4, 4)), 0)


@pytest.mark.parametrize("name", ["gap_fc", "toyadmos", "mobilebert_tiny"])
def test_backbone_fn_equals_forward_features(name):
    r = build_runner(name)
    for seed in range(5):
        x = r.sample_input(seed)
        np.testing.assert_allclose(r.backbone_fn(x), r.forward_fn(x)[1], rtol=1e-6)


@pytest.mark.parametrize("name", sorted(MODEL_CATALOG))
def test_catalogue_is_consistent(name):
    """The XAI hook is the layer's output, and both linear-head flags agree."""
    spec = MODEL_CATALOG[name]
    feature_elems = int(np.prod(RUNNER_FACTORIES[name]().feature_shape))
    assert spec.final_feature_layer.activation_elems == feature_elems
    assert spec.head_is_linear == head_is_linear(spec)


def test_toyadmos_cost_uses_the_eight_bottleneck_features():
    """transpose + backward over the 132,096-MAC decoder, then 8 features."""
    macs = 8 * 128 + 3 * 128 * 128 + 128 * 640
    assert estimate_gradcam_cycles(MODEL_CATALOG["toyadmos"]) == int(
        2 * 7.5 * macs + 64 + 3 * 8 + 7.5 * 8 + 20 * 1)
