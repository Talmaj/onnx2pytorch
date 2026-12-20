from unittest.mock import MagicMock

import numpy as np
import onnx
import torch
import pytest

from onnx2pytorch.convert.operations import convert_operations
from onnx2pytorch.operations import Hardsigmoid


@pytest.fixture
def x():
    return np.random.randn(3, 4, 5).astype(np.float32)


def test_hardsigmoid(x):
    alpha = 1 / 6
    beta = 1 / 2
    op = Hardsigmoid(alpha=alpha, beta=beta)
    # For pytorch's default values it should use torch's Hardsigmoid
    assert isinstance(op, torch.nn.Hardsigmoid)
    x = np.random.randn(3, 4, 5).astype(np.float32)
    y = np.clip(x * alpha + beta, 0, 1)
    out = op(torch.tensor(x))
    np.testing.assert_allclose(out, torch.tensor(y), rtol=1e-6, atol=1e-6)


def test_hardsigmoid_with_custom_alpha_and_beta(x):
    alpha = 0.2
    beta = 0.5
    op = Hardsigmoid(alpha=alpha, beta=beta)
    assert not isinstance(op, torch.nn.Hardsigmoid)
    y = np.clip(x * alpha + beta, 0, 1)
    out = op(torch.tensor(x))
    np.testing.assert_allclose(out, torch.tensor(y), rtol=1e-6, atol=1e-6)


def test_hardsigmoid_conversion():
    alpha = np.float32(0.2)
    beta = np.float32(0.5)
    node = onnx.helper.make_node(
        "HardSigmoid",
        inputs=["x"],
        outputs=["y"],
        alpha=alpha,
        beta=beta,
    )

    graph = MagicMock()
    graph.initializers = []
    graph.node = [node]
    converted_ops = list(convert_operations(graph, 10))
    op_id, op_name, op = converted_ops[0]
    assert isinstance(op, Hardsigmoid)
    assert op.alpha == alpha
    assert op.beta == beta


@pytest.mark.parametrize(
    "alpha",
    [
        1 / 6,
        float(np.float32(1 / 6)),
        np.float32(1 / 6),
        np.float64(1 / 6),
        torch.tensor(1 / 6, dtype=torch.float32),
        torch.tensor(1 / 6, dtype=torch.float64),
    ],
    ids=[
        "float",
        "float32_as_float",
        "np_float32",
        "np_float64",
        "torch_f32",
        "torch_f64",
    ],
)
@pytest.mark.parametrize(
    "beta",
    [0.5, np.float32(0.5), torch.tensor(0.5)],
    ids=["beta_float", "beta_np_float32", "beta_torch"],
)
def test_hardsigmoid_native_for_one_sixth_in_any_dtype(x, alpha, beta):
    op = Hardsigmoid(alpha=alpha, beta=beta)
    assert isinstance(op, torch.nn.Hardsigmoid)
    y = np.clip(x / 6 + 0.5, 0, 1)
    np.testing.assert_allclose(op(torch.tensor(x)), y, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "alpha",
    [
        0.16,
        0.17,
        np.float32(0.16),
        torch.tensor(0.17),
        # Next float32 values either side of 1/6: still a different slope.
        float(np.nextafter(np.float32(1 / 6), np.float32(0))),
        float(np.nextafter(np.float32(1 / 6), np.float32(1))),
    ],
    ids=["0.16", "0.17", "np_float32_0.16", "torch_0.17", "f32_below", "f32_above"],
)
def test_hardsigmoid_custom_for_slope_near_one_sixth(x, alpha):
    op = Hardsigmoid(alpha=alpha, beta=0.5)
    assert not isinstance(op, torch.nn.Hardsigmoid)
    y = np.clip(x * float(alpha) + 0.5, 0, 1)
    np.testing.assert_allclose(op(torch.tensor(x)), y, rtol=1e-6, atol=1e-6)


def test_hardsigmoid_custom_for_one_sixth_with_other_beta(x):
    op = Hardsigmoid(alpha=1 / 6, beta=0.4)
    assert not isinstance(op, torch.nn.Hardsigmoid)
    y = np.clip(x / 6 + 0.4, 0, 1)
    np.testing.assert_allclose(op(torch.tensor(x)), y, rtol=1e-6, atol=1e-6)


def test_hardsigmoid_one_sixth_at_x_equals_one():
    # The case from the report: alpha=0.16 must give 0.66, not 1/6 + 0.5.
    op = Hardsigmoid(alpha=0.16, beta=0.5)
    out = op(torch.tensor([1.0]))
    np.testing.assert_allclose(out, [0.66], rtol=1e-6)


@pytest.mark.parametrize(
    "alpha, native",
    [(1 / 6, True), (np.float32(1 / 6), True), (0.16, False), (0.17, False)],
    ids=["one_sixth", "np_float32_one_sixth", "0.16", "0.17"],
)
def test_hardsigmoid_conversion_from_onnx(alpha, native):
    # Goes through the real ONNX float32 attribute and extract_attributes.
    node = onnx.helper.make_node(
        "HardSigmoid", inputs=["x"], outputs=["y"], alpha=alpha, beta=0.5
    )
    graph = MagicMock()
    graph.initializers = []
    graph.node = [node]
    _, _, op = list(convert_operations(graph, 10))[0]
    assert isinstance(op, torch.nn.Hardsigmoid) is native
