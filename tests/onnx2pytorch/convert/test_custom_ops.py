"""The custom_ops hook of ConvertModel."""

import warnings

import numpy as np
import pytest
import torch
from onnx import TensorProto, helper

from onnx2pytorch.convert import ConvertModel
from onnx2pytorch.convert.attribute import extract_attributes

CUSTOM_DOMAIN = "com.example"


def make_model(nodes, inputs, outputs, domains=(), opset_version=17):
    graph = helper.make_graph(
        nodes,
        "custom_ops_test",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in outputs],
    )
    opsets = [helper.make_opsetid("", opset_version)]
    opsets += [helper.make_opsetid(d, 1) for d in domains]
    return helper.make_model(graph, opset_imports=opsets)


def custom_node_model(op_type="Scale", domain=CUSTOM_DOMAIN, **attributes):
    node = helper.make_node(op_type, ["x"], ["y"], domain=domain, **attributes)
    return make_model([node], ["x"], ["y"], domains=[domain] if domain else [])


class Scale(torch.nn.Module):
    def __init__(self, factor=2.0):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


def test_unknown_op_without_custom_ops_is_rejected():
    with pytest.raises(NotImplementedError, match="custom_ops"):
        ConvertModel(custom_node_model())


def test_custom_op_by_op_type():
    model = ConvertModel(custom_node_model(), custom_ops={"Scale": lambda n: Scale()})
    x = torch.randn(2, 3)
    torch.testing.assert_close(model(x), x * 2)


def test_custom_op_reads_node_attributes():
    def factory(node):
        return Scale(**{a.name: helper.get_attribute_value(a) for a in node.attribute})

    model = ConvertModel(custom_node_model(factor=3.0), custom_ops={"Scale": factory})
    x = torch.randn(4)
    torch.testing.assert_close(model(x), x * 3)


def test_custom_op_may_return_a_plain_function():
    model = ConvertModel(custom_node_model(), custom_ops={"Scale": lambda n: torch.neg})
    x = torch.randn(4)
    torch.testing.assert_close(model(x), -x)


def test_custom_op_by_domain_and_op_type():
    model = ConvertModel(
        custom_node_model(), custom_ops={(CUSTOM_DOMAIN, "Scale"): lambda n: Scale()}
    )
    x = torch.randn(4)
    torch.testing.assert_close(model(x), x * 2)


def test_domain_key_does_not_match_another_domain():
    with pytest.raises(NotImplementedError):
        ConvertModel(
            custom_node_model(domain="org.other"),
            custom_ops={(CUSTOM_DOMAIN, "Scale"): lambda n: Scale()},
        )


def test_domain_key_wins_over_op_type_key():
    model = ConvertModel(
        custom_node_model(),
        custom_ops={
            "Scale": lambda n: Scale(10.0),
            (CUSTOM_DOMAIN, "Scale"): lambda n: Scale(2.0),
        },
    )
    x = torch.randn(4)
    torch.testing.assert_close(model(x), x * 2)


def test_op_type_key_still_reports_the_unknown_domain():
    """A plain op_type key matches every domain, so it does not vouch for one."""
    with pytest.warns(UserWarning, match="not understood: com.example"):
        ConvertModel(custom_node_model(), custom_ops={"Scale": lambda n: Scale()})


def test_domain_key_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ConvertModel(
            custom_node_model(),
            custom_ops={(CUSTOM_DOMAIN, "Scale"): lambda n: Scale()},
        )


@pytest.mark.parametrize("key", ["Relu", ("", "Relu"), ("ai.onnx", "Relu")])
def test_overriding_a_builtin_warns_and_is_used(key):
    onnx_model = custom_node_model("Relu", domain="")
    with pytest.warns(UserWarning, match="overrides the built-in converter"):
        model = ConvertModel(onnx_model, custom_ops={key: lambda n: torch.neg})
    x = torch.randn(4)
    torch.testing.assert_close(model(x), -x)


def test_override_can_reuse_builtin_attribute_extraction():
    onnx_model = custom_node_model("LeakyRelu", domain="", alpha=0.5)
    with pytest.warns(UserWarning):
        model = ConvertModel(
            onnx_model,
            custom_ops={
                "LeakyRelu": lambda n: torch.nn.LeakyReLU(**extract_attributes(n))
            },
        )
    x = torch.tensor([-2.0, 2.0])
    torch.testing.assert_close(model(x), torch.tensor([-1.0, 2.0]))


def test_custom_op_with_several_outputs():
    node = helper.make_node("MinMax", ["x"], ["lo", "hi"], domain=CUSTOM_DOMAIN)
    plus = helper.make_node("Add", ["lo", "hi"], ["y"])
    onnx_model = make_model([node, plus], ["x"], ["y"], domains=[CUSTOM_DOMAIN])
    model = ConvertModel(
        onnx_model, custom_ops={"MinMax": lambda n: lambda x: (x.min(), x.max())}
    )
    x = torch.randn(5)
    torch.testing.assert_close(model(x), x.min() + x.max())


def test_custom_op_returning_the_wrong_number_of_outputs():
    node = helper.make_node("MinMax", ["x"], ["lo", "hi"], domain=CUSTOM_DOMAIN)
    onnx_model = make_model([node], ["x"], ["lo", "hi"], domains=[CUSTOM_DOMAIN])
    model = ConvertModel(
        onnx_model, custom_ops={"MinMax": lambda n: lambda x: (x.min(),)}
    )
    with pytest.raises(ValueError, match="returned 1 outputs, the node has 2"):
        model(torch.randn(5))


def test_custom_op_inside_a_subgraph():
    def branch(name):
        return helper.make_graph(
            [helper.make_node("Scale", ["x"], [name], domain=CUSTOM_DOMAIN)],
            name,
            [],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, None)],
        )

    node = helper.make_node(
        "If",
        ["cond"],
        ["y"],
        then_branch=branch("then_y"),
        else_branch=branch("else_y"),
    )
    graph = helper.make_graph(
        [node],
        "if_test",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, None),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(CUSTOM_DOMAIN, 1),
        ],
    )
    model = ConvertModel(onnx_model, custom_ops={"Scale": lambda n: Scale()})
    x = torch.randn(3)
    torch.testing.assert_close(model(torch.tensor(True), x), x * 2)


def test_custom_module_parameters_are_registered():
    class Learned(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x * self.weight

    model = ConvertModel(custom_node_model(), custom_ops={"Scale": lambda n: Learned()})
    assert len(list(model.parameters())) == 1


def test_debug_mode_accepts_a_correct_override():
    onnx_model = custom_node_model("Relu", domain="")
    with pytest.warns(UserWarning):
        model = ConvertModel(
            onnx_model, custom_ops={"Relu": lambda n: torch.relu}, debug=True
        )
    model(torch.randn(2, 3))
    # Debug mode must not change the graph outputs of the caller's model
    assert [o.name for o in onnx_model.graph.output] == ["y"]


def test_debug_mode_catches_a_wrong_override():
    onnx_model = custom_node_model("Relu", domain="")
    with pytest.warns(UserWarning):
        model = ConvertModel(
            onnx_model, custom_ops={"Relu": lambda n: torch.neg}, debug=True
        )
    with pytest.raises(AssertionError):
        model(torch.randn(2, 3))


@pytest.mark.parametrize("key", [1, ("only_domain",), (CUSTOM_DOMAIN, 1)])
def test_invalid_key_is_rejected(key):
    with pytest.raises(TypeError, match="keys"):
        ConvertModel(custom_node_model(), custom_ops={key: lambda n: Scale()})


def test_non_callable_factory_is_rejected():
    with pytest.raises(TypeError, match="must be a callable"):
        ConvertModel(custom_node_model(), custom_ops={"Scale": Scale()(torch.ones(1))})


def test_factory_returning_a_non_callable_is_rejected():
    with pytest.raises(TypeError, match="must return a callable"):
        ConvertModel(custom_node_model(), custom_ops={"Scale": lambda n: 42})


def matmul_add_model(add_domain=""):
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["y"], domain=add_domain),
    ]
    graph = helper.make_graph(
        nodes,
        "matmul_add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=[
            helper.make_tensor(
                "w", TensorProto.FLOAT, [3, 4], np.ones(12, dtype=np.float32)
            ),
            helper.make_tensor(
                "b", TensorProto.FLOAT, [4], np.ones(4, dtype=np.float32)
            ),
        ],
    )
    opsets = [helper.make_opsetid("", 17)]
    if add_domain:
        opsets.append(helper.make_opsetid(add_domain, 1))
    return helper.make_model(graph, opset_imports=opsets)


def test_custom_add_after_matmul_is_not_fused_into_linear():
    """The MatMul converter folds a following Add into nn.Linear as its bias."""
    called = []

    def factory(node):
        called.append(node.op_type)
        return torch.sub

    with pytest.warns(UserWarning, match="overrides the built-in converter"):
        model = ConvertModel(matmul_add_model(), custom_ops={"Add": factory})
    assert called == ["Add"]
    x = torch.randn(2, 3)
    torch.testing.assert_close(model(x), x @ torch.ones(3, 4) - 1)


def test_custom_domain_add_after_matmul_is_not_fused_into_linear():
    model = ConvertModel(
        matmul_add_model(add_domain=CUSTOM_DOMAIN),
        custom_ops={(CUSTOM_DOMAIN, "Add"): lambda n: torch.sub},
    )
    x = torch.randn(2, 3)
    torch.testing.assert_close(model(x), x @ torch.ones(3, 4) - 1)


def test_standard_add_after_matmul_is_still_fused():
    model = ConvertModel(matmul_add_model())
    assert any(
        isinstance(m, torch.nn.Linear) and m.bias is not None for m in model.children()
    )
    x = torch.randn(2, 3)
    torch.testing.assert_close(model(x), x @ torch.ones(3, 4) + 1)


@pytest.mark.parametrize("op_type", ["If", "Loop", "Scan", "SequenceMap"])
def test_custom_op_named_like_a_subgraph_op(op_type):
    """Activation tracking must not take the custom operator for a subgraph."""
    onnx_model = custom_node_model(op_type)
    model = ConvertModel(
        onnx_model, custom_ops={(CUSTOM_DOMAIN, op_type): lambda n: Scale()}
    )
    x = torch.randn(3)
    torch.testing.assert_close(model(x), x * 2)


@pytest.mark.parametrize("op_type", ["If", "Loop"])
def test_override_of_a_builtin_subgraph_op(op_type):
    node = helper.make_node(op_type, ["x"], ["y"])
    onnx_model = make_model([node], ["x"], ["y"])
    with pytest.warns(UserWarning, match="overrides the built-in converter"):
        model = ConvertModel(onnx_model, custom_ops={op_type: lambda n: Scale()})
    x = torch.randn(3)
    torch.testing.assert_close(model(x), x * 2)


def test_custom_op_with_an_omitted_trailing_output():
    node = helper.make_node("MinMax", ["x"], ["lo", ""], domain=CUSTOM_DOMAIN)
    onnx_model = make_model([node], ["x"], ["lo"], domains=[CUSTOM_DOMAIN])
    model = ConvertModel(onnx_model, custom_ops={"MinMax": lambda n: torch.min})
    x = torch.randn(4, 5)
    torch.testing.assert_close(model(x), x.min())


def test_custom_op_with_an_omitted_middle_output():
    node = helper.make_node("Stats", ["x"], ["lo", "", "hi"], domain=CUSTOM_DOMAIN)
    plus = helper.make_node("Add", ["lo", "hi"], ["y"])
    onnx_model = make_model([node, plus], ["x"], ["y"], domains=[CUSTOM_DOMAIN])
    model = ConvertModel(
        onnx_model, custom_ops={"Stats": lambda n: lambda x: (x.min(), x.max())}
    )
    x = torch.randn(5)
    torch.testing.assert_close(model(x), x.min() + x.max())
