"""ILP-based formal verification for quantized neural networks (QVIP).

Implements the core QVIP verification approach from Zhang et al. (ASE'22):
  1. Encode QNN as integer linear constraints via piecewise constant functions
  2. Use interval analysis to prune infeasible ReLU intervals
  3. Verify local robustness: given input x ± r, does argmax(output) stay the same?
  4. Compute maximum robustness radius via binary search

The encoding uses Boolean variables for the saturating-ReLU regions and
encodes the negated robustness property: for some class g != true_class the
network prefers g, i.e. output[g] > output[true_class], or the two are equal
and g has the lower index (argmax takes the first maximum). If the integer
program is infeasible for every g, the network is robust.

Soundness contract:
  - ROBUST is only returned when interval analysis, exhaustive enumeration or
    an infeasible integer program proves it.
  - NOT_ROBUST always carries a counterexample that lies in the perturbation
    region and was re-checked with the exact integer forward pass.
  - Everything else (solver limit, numerically unusable solution, l2 ball
    over-approximated by a box) is UNKNOWN.

Small regions are enumerated; larger ones are solved exactly as a
mixed-integer program with scipy.optimize.milp (HiGHS).

References:
    - QVIP (Zhang et al., ASE'22): Sections 3-4
    - SNAX GeMM: INT8 symmetric per-tensor quantization
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from math import isqrt
from typing import Dict, List, Optional, Tuple

from scipy.optimize import Bounds as VariableBounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from .quantization import QuantConfig, quantize_uniform
from .bound_propagation import (
    Bounds,
    LayerSpec,
    propagate_linear,
    propagate_network,
    propagate_rescale,
    classify_relu_neurons,
    compute_input_bounds_linf,
    output_robustness_check,
)


#: Perturbation regions with at most this many points are enumerated exactly.
MAX_ENUM_POINTS = 100_000

NORMS = ("linf", "l1", "l2")


class VerifyResult(Enum):
    """Result of a robustness verification query."""
    ROBUST = "robust"           # proved robust (ILP infeasible for all adv classes)
    NOT_ROBUST = "not_robust"   # found counterexample
    UNKNOWN = "unknown"         # solver could not determine (timeout/numerical)


@dataclass
class VerifyReport:
    """Detailed verification report.

    Attributes:
        result: verification outcome
        true_class: the class being verified
        radius: attack radius tested
        counterexample: adversarial input if NOT_ROBUST (quantized integer values)
        adversarial_class: class of counterexample if NOT_ROBUST
        n_constraints: total ILP constraints generated
        n_variables: total ILP variables
        n_relu_crossing: number of crossing ReLU neurons (need Boolean vars)
        bounds_sufficient: True if interval analysis alone proved robustness
    """
    result: VerifyResult
    true_class: int
    radius: int
    counterexample: Optional[np.ndarray] = None
    adversarial_class: Optional[int] = None
    n_constraints: int = 0
    n_variables: int = 0
    n_relu_crossing: int = 0
    bounds_sufficient: bool = False


@dataclass
class QNN:
    """Quantized Neural Network for verification.

    A feed-forward QNN with quantized weights, biases, and activations.
    Layers alternate: linear -> relu -> linear -> relu -> ... -> linear (output).

    Attributes:
        weights: list of weight matrices (int32), one per linear layer
        biases: list of bias vectors (int32), one per linear layer
        config_in: input quantization config
        config_w: weight quantization config
        config_out: output/hidden quantization config
    """
    weights: List[np.ndarray]
    biases: List[np.ndarray]
    config_in: QuantConfig
    config_w: QuantConfig
    config_out: QuantConfig

    @property
    def n_layers(self) -> int:
        """Number of linear layers (including output)."""
        return len(self.weights)

    @property
    def input_size(self) -> int:
        return self.weights[0].shape[1]

    @property
    def output_size(self) -> int:
        return self.weights[-1].shape[0]

    @property
    def layer_sizes(self) -> List[int]:
        """Sizes: [input, hidden1, ..., output]."""
        sizes = [self.input_size]
        for W in self.weights:
            sizes.append(W.shape[0])
        return sizes

    def layer_shift(self, i: int) -> int:
        """Right shift that rescales layer i's accumulator to config_out.

        Products of layer i carry F_w fractional bits plus those of its input
        (F_in for the first layer, F_out afterwards).
        """
        return self.config_w.frac_bits + self.input_frac_bits(i) - self.config_out.frac_bits

    def input_frac_bits(self, i: int) -> int:
        """Fractional bits of layer i's input."""
        return (self.config_in if i == 0 else self.config_out).frac_bits

    def clip_range(self, i: int) -> Tuple[int, int]:
        """Output range of layer i; hidden layers include the ReLU."""
        lb, ub = self.config_out.clamp_lb, self.config_out.clamp_ub
        return (max(lb, 0) if i < self.n_layers - 1 else lb), ub

    def aligned_bias(self, i: int) -> np.ndarray:
        """Bias of layer i (quantized with config_w) at accumulator scale."""
        return self.biases[i].astype(np.int64) * 2 ** self.input_frac_bits(i)

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        """Integer forward pass for a batch, per QVIP Section 2.2.

        Each layer computes

            y = clamp(floor((W @ x + b * 2^F_x) / 2^(F_w + F_x - F_out)))

        where F_x are the fractional bits of the layer input, and hidden
        layers clamp from below at 0 (ReLU).

        Args:
            X: quantized inputs, shape (n, input_size)

        Returns:
            Output logits (int32), shape (n, output_size)
        """
        h = np.asarray(X).astype(np.int64)
        for i, W in enumerate(self.weights):
            h = h @ W.T.astype(np.int64) + self.aligned_bias(i)
            shift = self.layer_shift(i)
            h = h >> shift if shift >= 0 else h << -shift  # >> floors
            h = np.clip(h, *self.clip_range(i))
        return h.astype(np.int32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass for a single quantized input; see forward_batch."""
        return self.forward_batch(np.asarray(x)[np.newaxis, :])[0]

    def classify(self, x: np.ndarray) -> int:
        """Return predicted class for quantized input."""
        return int(np.argmax(self.forward(x)))


def _build_layer_specs(qnn: QNN) -> List[LayerSpec]:
    """Convert QNN to LayerSpecs for bound propagation.

    Every layer, the output included, becomes linear -> rescale -> clamp,
    with a ReLU before the clamp of hidden layers.
    """
    specs = []
    for i, W in enumerate(qnn.weights):
        specs.append(LayerSpec(
            layer_type='linear',
            weights=W.astype(np.float64),
            bias=qnn.aligned_bias(i).astype(np.float64),
        ))
        specs.append(LayerSpec(layer_type='rescale', shift=qnn.layer_shift(i)))
        if i < qnn.n_layers - 1:
            specs.append(LayerSpec(layer_type='relu'))
        specs.append(LayerSpec(
            layer_type='clamp',
            clamp_lb=qnn.config_out.clamp_lb,
            clamp_ub=qnn.config_out.clamp_ub,
        ))
    return specs


def _in_ball(delta: np.ndarray, radius: int, norm: str) -> np.ndarray:
    """Row-wise membership of integer perturbations in the L_p ball."""
    delta = np.abs(np.atleast_2d(delta).astype(np.int64))
    if norm == "linf":
        return delta.max(axis=1) <= radius
    if norm == "l1":
        return delta.sum(axis=1) <= radius
    return (delta ** 2).sum(axis=1) <= radius ** 2


def verify_robustness(
    qnn: QNN,
    x: np.ndarray,
    true_class: int,
    radius: int,
    norm: str = "linf",
    time_limit: float = 60.0,
) -> VerifyReport:
    """Verify local robustness of a QNN at input x with attack radius r.

    Checks whether all integer inputs in the L_p ball of radius r around x
    (clipped to the input range) are classified as ``true_class``.

    Strategy:
    1. Interval bound propagation; return ROBUST if it is already sufficient
    2. Enumerate the region if it has at most MAX_ENUM_POINTS points
    3. Otherwise solve one exact integer program per adversarial class

    For ``norm="l2"`` step 3 covers the ball with its bounding box and L1
    ball: ROBUST stays a proof, but a solution outside the L2 ball yields
    UNKNOWN.

    Args:
        qnn: quantized neural network
        x: quantized input (int32 array)
        true_class: correct class index
        radius: attack radius in quantized space (>= 0)
        norm: perturbation norm ("linf", "l1", "l2")
        time_limit: solver limit in seconds per adversarial class

    Returns:
        VerifyReport with result and diagnostics
    """
    if norm not in NORMS:
        raise ValueError(f"unknown norm {norm!r}, expected one of {NORMS}")
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    x = np.asarray(x, dtype=np.int32)

    # The L_inf box contains the L1 and L2 balls of the same radius.
    input_bounds = compute_input_bounds_linf(x, radius, qnn.config_in)
    layer_specs = _build_layer_specs(qnn)
    all_bounds = propagate_network(input_bounds, layer_specs)

    n_crossing = sum(
        int(classify_relu_neurons(all_bounds[i])[2].sum())
        for i, spec in enumerate(layer_specs) if spec.layer_type == 'relu'
    )
    report = VerifyReport(
        result=VerifyResult.UNKNOWN,
        true_class=true_class,
        radius=radius,
        n_relu_crossing=n_crossing,
    )

    if output_robustness_check(all_bounds[-1], true_class):
        report.result = VerifyResult.ROBUST
        report.bounds_sufficient = True
        return report

    n_points = 1
    for lb, ub in zip(input_bounds.lb, input_bounds.ub):
        n_points *= int(ub - lb) + 1  # Python int: cannot overflow
    if n_points <= MAX_ENUM_POINTS:
        return _verify_enumerate(qnn, x, input_bounds, norm, report)
    return _verify_milp(qnn, x, input_bounds, norm, time_limit, report)


def _verify_enumerate(
    qnn: QNN,
    x: np.ndarray,
    input_bounds: Bounds,
    norm: str,
    report: VerifyReport,
) -> VerifyReport:
    """Exact verification by classifying every integer input in the region."""
    axes = [np.arange(int(lb), int(ub) + 1)
            for lb, ub in zip(input_bounds.lb, input_bounds.ub)]
    grids = np.meshgrid(*axes, indexing='ij')
    points = np.stack([g.ravel() for g in grids], axis=-1)
    points = points[_in_ball(points - x, report.radius, norm)]

    report.n_variables = qnn.input_size
    preds = np.argmax(qnn.forward_batch(points), axis=1)
    wrong = np.flatnonzero(preds != report.true_class)
    if wrong.size:
        report.result = VerifyResult.NOT_ROBUST
        report.counterexample = points[wrong[0]].astype(np.int32)
        report.adversarial_class = int(preds[wrong[0]])
    else:
        report.result = VerifyResult.ROBUST
    return report


class _IntegerProgram:
    """Incrementally built integer program: variable bounds + sparse rows."""

    def __init__(self) -> None:
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.rows: List[Dict[int, float]] = []
        self.row_lb: List[float] = []
        self.row_ub: List[float] = []

    def add_vars(self, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
        """Add integer variables and return their indices."""
        start = len(self.lb)
        self.lb.extend(float(v) for v in lb)
        self.ub.extend(float(v) for v in ub)
        return np.arange(start, len(self.lb))

    def add_row(self, coef: Dict[int, float], lb: float = -np.inf, ub: float = np.inf) -> None:
        """Add lb <= sum(coef[v] * v) <= ub."""
        self.rows.append(coef)
        self.row_lb.append(lb)
        self.row_ub.append(ub)

    def add_clip(self, z: int, lo: int, hi: int) -> int:
        """Add y = clip(z, lo, hi) and return y's index.

        Regions that the bounds of z exclude need no Boolean variable (QVIP
        Section 3.5). Otherwise ``low`` / ``high`` select saturation at
        lo / hi, and the big-M constants are the exact bounds of z.
        """
        l, u = self.lb[z], self.ub[z]
        y = int(self.add_vars([min(max(l, lo), hi)], [min(max(u, lo), hi)])[0])
        if u <= lo or l >= hi:
            return y  # saturated: y's bounds already fix it
        above, below = {y: 1.0, z: -1.0}, {y: 1.0, z: -1.0}
        if u > hi:
            high = int(self.add_vars([0], [1])[0])
            above[high] = u - hi                                      # y >= z unless high
            self.add_row({y: 1.0, high: -float(hi - lo)}, lb=lo)      # high -> y >= hi
        if l < lo:
            low = int(self.add_vars([0], [1])[0])
            below[low] = -(lo - l)                                    # y <= z unless low
            self.add_row({y: 1.0, low: float(hi - lo)}, ub=hi)        # low -> y <= lo
        self.add_row(above, lb=0.0)
        self.add_row(below, ub=0.0)
        return y

    def constraint(self) -> LinearConstraint:
        data, cols, ptr = [], [], [0]
        for row in self.rows:
            cols.extend(row.keys())
            data.extend(row.values())
            ptr.append(len(cols))
        A = csr_matrix((data, cols, ptr), shape=(len(self.rows), len(self.lb)))
        return LinearConstraint(A, self.row_lb, self.row_ub)


def _encode_network(
    qnn: QNN, x: np.ndarray, input_bounds: Bounds, radius: int, norm: str,
) -> Tuple[_IntegerProgram, np.ndarray, np.ndarray]:
    """Encode region + network exactly. Returns (program, inputs, outputs)."""
    prog = _IntegerProgram()
    inputs = prog.add_vars(input_bounds.lb, input_bounds.ub)

    if norm != "linf":
        # |x' - x| <= t, sum(t) <= r. An L2 ball lies in the L1 ball of radius
        # sqrt(n) * r (Cauchy-Schwarz).
        limit = radius if norm == "l1" else isqrt(len(x) * radius ** 2)
        t = prog.add_vars(np.zeros(len(x)), np.full(len(x), radius))
        for xi, ti, x0 in zip(inputs, t, x):
            prog.add_row({int(xi): 1.0, int(ti): -1.0}, ub=float(x0))
            prog.add_row({int(xi): 1.0, int(ti): 1.0}, lb=float(x0))
        prog.add_row({int(ti): 1.0 for ti in t}, ub=float(limit))

    h = inputs
    for i, W in enumerate(qnn.weights):
        h_bounds = Bounds([prog.lb[v] for v in h], [prog.ub[v] for v in h])
        bias, shift = qnn.aligned_bias(i), qnn.layer_shift(i)
        acc = propagate_linear(h_bounds, W, bias)
        z_bounds = propagate_rescale(acc, shift)
        z = prog.add_vars(z_bounds.lb, z_bounds.ub)
        for j, zj in enumerate(z):
            # z = floor(acc / 2^s)  <=>  0 <= acc - 2^s * z <= 2^s - 1
            up, down = 2 ** max(-shift, 0), 2 ** max(shift, 0)
            row = {int(v): float(w * up) for v, w in zip(h, W[j]) if w}
            row[int(zj)] = -float(down)
            offset = float(bias[j] * up)
            prog.add_row(row, lb=-offset, ub=down - 1 - offset)
        h = np.array([prog.add_clip(int(zj), *qnn.clip_range(i)) for zj in z])
    return prog, inputs, h


def _verify_milp(
    qnn: QNN,
    x: np.ndarray,
    input_bounds: Bounds,
    norm: str,
    time_limit: float,
    report: VerifyReport,
) -> VerifyReport:
    """Exact verification: one integer feasibility problem per wrong class."""
    c = report.true_class
    prog, inputs, out = _encode_network(qnn, x, input_bounds, report.radius, norm)
    report.n_variables = len(prog.lb)
    report.n_constraints = len(prog.rows) + 1

    inconclusive = False
    for g in range(qnn.output_size):
        if g == c:
            continue
        margin = 0 if g < c else 1  # argmax returns the first maximum
        if prog.ub[out[g]] < prog.lb[out[c]] + margin:
            continue  # interval bounds exclude this class
        prog.add_row({int(out[g]): 1.0, int(out[c]): -1.0}, lb=float(margin))
        res = milp(
            c=np.zeros(len(prog.lb)),
            constraints=prog.constraint(),
            integrality=np.ones(len(prog.lb)),
            bounds=VariableBounds(prog.lb, prog.ub),
            options={"time_limit": time_limit},
        )
        for col in (prog.rows, prog.row_lb, prog.row_ub):
            col.pop()

        if res.status == 2:
            continue  # infeasible: g can never win
        if res.x is not None:
            cand = np.rint(res.x[inputs]).astype(np.int32)
            pred = qnn.classify(cand)
            if (pred != c and input_bounds.contains(cand)
                    and _in_ball(cand - x, report.radius, norm)[0]):
                report.result = VerifyResult.NOT_ROBUST
                report.counterexample = cand
                report.adversarial_class = pred
                return report
        inconclusive = True

    report.result = VerifyResult.UNKNOWN if inconclusive else VerifyResult.ROBUST
    return report


def compute_max_robustness_radius(
    qnn: QNN,
    x: np.ndarray,
    true_class: int,
    max_radius: int = 30,
    norm: str = "linf",
) -> Tuple[int, List[VerifyReport]]:
    """Compute maximum robustness radius via binary search (QVIP Algorithm 1).

    Finds the largest r for which robustness w.r.t. R̂_p(x, r) is *proved*.
    An UNKNOWN verdict counts as not proved, so the result is a safe lower
    bound; it is the exact radius if no report is UNKNOWN.

    Args:
        qnn: quantized neural network
        x: quantized input
        true_class: correct class
        max_radius: upper bound on search
        norm: perturbation norm

    Returns:
        Tuple of (max_robust_radius, list of reports from binary search)
    """
    reports = []
    if max_radius < 1:
        return 0, reports

    # First check r=1
    report = verify_robustness(qnn, x, true_class, radius=1, norm=norm)
    reports.append(report)
    if report.result != VerifyResult.ROBUST:
        return 0, reports

    # Binary search between 1 and max_radius
    r_lb = 1
    r_ub = max_radius

    # Quick check: is max_radius robust?
    report = verify_robustness(qnn, x, true_class, radius=max_radius, norm=norm)
    reports.append(report)
    if report.result == VerifyResult.ROBUST:
        return max_radius, reports

    # Binary search
    while r_lb < r_ub - 1:
        r_mid = (r_lb + r_ub) // 2
        report = verify_robustness(qnn, x, true_class, radius=r_mid, norm=norm)
        reports.append(report)

        if report.result == VerifyResult.ROBUST:
            r_lb = r_mid
        else:
            r_ub = r_mid

    return r_lb, reports


def verify_quantization_safety(
    weights_float: List[np.ndarray],
    biases_float: List[np.ndarray],
    x_float: np.ndarray,
    config_in: QuantConfig,
    config_w: QuantConfig,
    config_out: QuantConfig,
    radius: int = 1,
) -> VerifyReport:
    """Verify that quantization preserves classification for a given input.

    Quantizes the float model, then verifies the QNN is locally robust
    at the quantized input with the *float* model's class. With radius=0 this
    answers: "does the quantized model agree with the float model here?"

    Biases share config_w with the weights, so they must fit its range.

    Args:
        weights_float: float weight matrices per layer
        biases_float: float bias vectors per layer
        x_float: float input
        config_in: input quantization config
        config_w: weight quantization config
        config_out: output quantization config
        radius: attack radius (0 = exact match, >0 = robustness check)

    Returns:
        VerifyReport
    """
    # Quantize weights and biases
    weights_q = [quantize_uniform(w, config_w) for w in weights_float]
    biases_q = [quantize_uniform(b, config_w) for b in biases_float]

    # Quantize input
    x_q = quantize_uniform(x_float, config_in)

    # Build QNN
    qnn = QNN(
        weights=weights_q,
        biases=biases_q,
        config_in=config_in,
        config_w=config_w,
        config_out=config_out,
    )

    # Get float model prediction
    h = x_float.copy()
    for i, (W, b) in enumerate(zip(weights_float, biases_float)):
        h = W @ h + b
        if i < len(weights_float) - 1:
            h = np.maximum(h, 0)
    float_class = int(np.argmax(h))

    # Verify QNN robustness at quantized input
    return verify_robustness(qnn, x_q, float_class, radius)
