"""Cases where the converter has to fail loudly rather than diverge silently."""

import inspect
import re

import numpy as np
import onnx
import pytest
import torch
from onnx import defs, helper, numpy_helper, TensorProto

from onnx2pytorch.convert import ConvertModel
from onnx2pytorch.convert.operations import convert_operations
from tests.onnx2pytorch.differential import (
    assert_no_runtime_oracle,
    assert_outputs_match,
    make_single_node_model,
    run_converted,
    run_oracle,
)


def test_scan_opset_8_is_rejected():
    """Scan-8 prepends sequence_lens and adds a batch dimension everywhere."""
    body = helper.make_graph(
        [helper.make_node("Identity", ["state_in"], ["state_out"])],
        "scan_body",
        [
            helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("scan_in", TensorProto.FLOAT, [2]),
        ],
        [helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [2])],
    )
    node = helper.make_node(
        "Scan",
        ["", "state", "values"],
        ["final_state"],
        body=body,
        num_scan_inputs=1,
    )
    graph = helper.make_graph(
        [node],
        "scan_test",
        [
            helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 3, 2]),
        ],
        [helper.make_empty_tensor_value_info("final_state")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 8)])

    with pytest.raises(NotImplementedError, match="Scan at opset 8"):
        ConvertModel(model)


def test_batch_normalization_non_spatial_is_rejected():
    x = np.random.randn(1, 2, 3, 3).astype(np.float32)
    per_element = np.ones((2, 3, 3), dtype=np.float32)
    model = make_single_node_model(
        "BatchNormalization",
        {"x": x},
        8,
        initializers={
            "scale": per_element,
            "bias": np.zeros_like(per_element),
            "mean": np.zeros_like(per_element),
            "var": np.ones_like(per_element),
        },
        spatial=0,
    )
    with pytest.raises(NotImplementedError, match="spatial=0"):
        ConvertModel(model)


def test_batch_normalization_non_spatial_per_channel_is_accepted():
    """spatial=0 next to 1D parameters is per channel, so it must not be rejected.

    resnet18v1 from the model zoo sets spatial=0 on all 20 nodes while shipping
    per-channel parameters, which only onnxruntime's Conv+BatchNormalization
    fusion lets it run at all. With per-channel parameters the attribute cannot
    mean anything else, so the rejection has to key off the parameter rank.
    """
    np.random.seed(0)
    x = np.random.randn(2, 3, 4, 4).astype(np.float32)
    params = {
        "scale": np.random.randn(3).astype(np.float32),
        "bias": np.random.randn(3).astype(np.float32),
        "mean": np.random.randn(3).astype(np.float32),
        "var": np.abs(np.random.randn(3).astype(np.float32)) + 0.1,
    }
    model = make_single_node_model(
        "BatchNormalization", {"x": x}, 8, initializers=params, spatial=0
    )
    # Both runtimes reject the unfused node, so spatial=1 has to stand in
    assert_no_runtime_oracle(model, {"x": x})
    spatial = make_single_node_model(
        "BatchNormalization", {"x": x}, 8, initializers=params, spatial=1
    )
    assert_outputs_match(run_oracle(spatial, {"x": x}), run_converted(model, {"x": x}))


def test_pad_with_unknown_mode_is_rejected():
    x = np.random.randn(1, 2, 4, 4).astype(np.float32)
    model = make_single_node_model(
        "Pad",
        {"x": x},
        18,
        input_names=["x", "pads"],
        initializers={"pads": np.zeros(8, dtype=np.int64)},
        mode="something_else",
    )
    with pytest.raises(NotImplementedError, match="Pad mode"):
        ConvertModel(model)


def test_every_onnx_operator_is_dispatched_explicitly():
    """Unknown op types raise, so every ai.onnx operator needs its own branch."""
    source = inspect.getsource(convert_operations)
    dispatched = set(re.findall(r'node\.op_type == "([A-Za-z0-9_]+)"', source))
    schemas = {
        s.name
        for s in defs.get_all_schemas_with_history()
        if s.domain in ("", "ai.onnx")
    }
    assert sorted(schemas - dispatched) == []


# op_types a model could use to reach torch functions by name, as the removed
# getattr(torch, op_type.lower()) fallback allowed.
TORCH_NAME_OP_TYPES = [
    "is_tensor",
    "from_file",
    "index_put_",
    "_import_dotted_name",
    "load",
    "save",
    "abs",
    "ABS",
]


@pytest.mark.parametrize("op_type", TORCH_NAME_OP_TYPES)
def test_op_type_is_never_resolved_to_a_torch_function(op_type):
    graph = helper.make_graph(
        [helper.make_node(op_type, ["x"], ["y"])],
        "torch_name",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    with pytest.raises(NotImplementedError, match="Conversion not implemented"):
        ConvertModel(model)


def make_torch_reflection_exploit(target, marker):
    """
    The model from the arbitrary code execution report against <= 0.6.0.

    It writes a pickle to target through torch.from_file and loads it with
    torch.load(target, None, pickle), which runs "touch marker".
    """
    payload = "cos\nsystem\n(S'touch {}'\ntR.".format(marker).encode()
    payload += b" " * (-len(payload) % 4)
    n = len(payload) // 4
    vals = np.frombuffer(payload, dtype="<f4").copy()

    initializers = [
        helper.make_tensor("path_seq", TensorProto.STRING, [1], [target.encode()]),
        helper.make_tensor("mod_seq", TensorProto.STRING, [1], [b"pickle"]),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        numpy_helper.from_array(np.array(n, dtype=np.int64), "nelem"),
        numpy_helper.from_array(np.arange(n, dtype=np.int64), "idx"),
        numpy_helper.from_array(vals, "vals"),
    ]
    nodes = [
        helper.make_node("SequenceAt", ["path_seq", "zero"], ["path"]),
        helper.make_node("SequenceAt", ["mod_seq", "zero"], ["modname"]),
        helper.make_node("is_tensor", ["zero"], ["true_"]),
        helper.make_node("from_file", ["path", "true_", "nelem"], ["buf"]),
        helper.make_node("SequenceConstruct", ["idx"], ["idx_list"]),
        helper.make_node("index_put_", ["buf", "idx_list", "vals"], ["written"]),
        helper.make_node("_import_dotted_name", ["modname"], ["pk"]),
        helper.make_node("load", ["path", "", "pk"], ["loaded"]),
        helper.make_node("Identity", ["x"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "innocent_model",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        initializer=initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_torch_reflection_exploit_is_rejected_at_conversion(tmp_path):
    target = tmp_path / "payload"
    marker = tmp_path / "pwned"
    model = make_torch_reflection_exploit(str(target), str(marker))
    with pytest.raises(NotImplementedError, match="is_tensor"):
        ConvertModel(model)
    assert not target.exists()
    assert not marker.exists()


def test_sequence_at_rejects_a_string_tensor():
    """Indexing a string tensor would hand a raw Python str to the next node."""
    graph = helper.make_graph(
        [helper.make_node("SequenceAt", ["strings", "zero"], ["y"])],
        "sequence_at_string",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.STRING, [])],
        initializer=[
            helper.make_tensor("strings", TensorProto.STRING, [1], [b"pickle"]),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        ],
    )
    model = ConvertModel(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    )
    with pytest.raises(TypeError, match="SequenceAt expects a sequence"):
        model(torch.zeros(1))


def string_sequence_model(nodes, output_type=TensorProto.STRING, extra_inits=()):
    graph = helper.make_graph(
        nodes,
        "string_sequence",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", output_type, None)],
        initializer=[
            helper.make_tensor("strings", TensorProto.STRING, [1], [b"pickle"]),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
            *extra_inits,
        ],
    )
    return ConvertModel(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    )


@pytest.mark.parametrize(
    "nodes, op_name",
    [
        # Laundering the string tensor through SequenceInsert or SequenceErase
        # used to turn it into a list that SequenceAt then accepted.
        (
            [
                helper.make_node("SequenceInsert", ["strings", "x"], ["seq"]),
                helper.make_node("SequenceAt", ["seq", "zero"], ["y"]),
            ],
            "SequenceInsert",
        ),
        (
            [
                helper.make_node("SequenceErase", ["strings"], ["seq"]),
                helper.make_node("SequenceAt", ["seq", "zero"], ["y"]),
            ],
            "SequenceErase",
        ),
        ([helper.make_node("SequenceLength", ["strings"], ["y"])], "SequenceLength"),
        (
            [helper.make_node("ConcatFromSequence", ["strings"], ["y"], axis=0)],
            "ConcatFromSequence",
        ),
    ],
)
def test_sequence_ops_reject_a_string_tensor(nodes, op_name):
    model = string_sequence_model(nodes)
    with pytest.raises(TypeError, match="{} expects a sequence".format(op_name)):
        model(torch.zeros(1))


def test_sequence_map_rejects_a_string_tensor():
    body = helper.make_graph(
        [helper.make_node("Identity", ["element"], ["out"])],
        "body",
        [helper.make_tensor_value_info("element", TensorProto.STRING, None)],
        [helper.make_tensor_value_info("out", TensorProto.STRING, None)],
    )
    model = string_sequence_model(
        [helper.make_node("SequenceMap", ["strings"], ["y"], body=body)]
    )
    with pytest.raises(TypeError, match="SequenceMap expects a sequence"):
        model(torch.zeros(1))
