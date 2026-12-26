import warnings
from collections import defaultdict
from functools import partial

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from onnx import numpy_helper
from torch.nn.modules.linear import Identity

from onnx2pytorch.convert.attribute import extract_attributes
from onnx2pytorch.convert.layer import (
    convert_layer,
    convert_linear_layer,
    convert_batch_norm_layer,
    convert_instance_norm_layer,
    convert_gru_layer,
    convert_lstm_layer,
    convert_rnn_layer,
)
from onnx2pytorch.operations import *
from onnx2pytorch.operations.base import OperatorWrapper
from onnx2pytorch.operations import Resize, Upsample, Hardsigmoid
from onnx2pytorch.utils import (
    get_inputs_names,
    get_outputs_names,
    value_wrapper,
)


def get_buffer_name(param_name):
    """
    Convert name of initializer to valid name for nn.Module attribute.
    """
    return "_initializer_{}".format(param_name.replace(".", "_"))


MISSING_INITIALIZER = object()


def get_init_parameter(modules, item, default=MISSING_INITIALIZER):
    """
    Look in modules for the item, and if not found return default.

    Parameters
    ----------
    modules: list of nn.Modules
        Modules whose attributes to search.
    item: str
        Name of initializer in ONNX model.
    default: torch.Tensor
        Tensor to return if item not found. Without one a missing initializer
        raises, rather than feeding the operator something unrelated.
    """
    item_name = get_buffer_name(item)
    for mod in modules:
        if hasattr(mod, item_name):
            return getattr(mod, item_name)
    if default is MISSING_INITIALIZER:
        raise KeyError(
            "'{}' is neither an activation nor an initializer of the graph".format(item)
        )
    return default


def _is_only_consumer(onnx_graph, value_name, node_index):
    """Whether the node at node_index is the only reader of value_name."""
    if any(out.name == value_name for out in onnx_graph.output):
        return False
    return not any(
        value_name in other.input
        for j, other in enumerate(onnx_graph.node)
        if j != node_index
    )


DEFAULT_DOMAINS = ("", "ai.onnx")


def normalize_custom_ops(custom_ops):
    """
    Validate user supplied custom_ops and key them by (domain, op_type).

    A plain op_type key matches nodes of any domain and is stored with domain
    None. A (domain, op_type) key only matches nodes of that domain. Warns when
    a key overrides an operator that has a built-in converter.
    """
    if not custom_ops:
        return {}
    normalized = {}
    for key, factory in custom_ops.items():
        if isinstance(key, str):
            domain, op_type = None, key
        elif (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(k, str) for k in key)
        ):
            domain, op_type = key
            if domain in DEFAULT_DOMAINS:
                domain = ""
        else:
            raise TypeError(
                "custom_ops keys must be an op_type or a (domain, op_type) tuple "
                "of strings, got {!r}.".format(key)
            )
        if not callable(factory):
            raise TypeError(
                "custom_ops[{!r}] must be a callable taking the onnx node, "
                "got {}.".format(key, type(factory).__name__)
            )
        if domain in (None, "") and onnx.defs.has(op_type):
            warnings.warn(
                "custom_ops overrides the built-in converter for op_type={}.".format(
                    op_type
                ),
                UserWarning,
                stacklevel=3,
            )
        normalized[(domain, op_type)] = factory
    return normalized


def find_custom_op(custom_ops, node):
    """Return the custom_ops factory registered for node, or None."""
    if not custom_ops:
        return None
    domain = "" if node.domain in DEFAULT_DOMAINS else node.domain
    factory = custom_ops.get((domain, node.op_type))
    if factory is None:
        factory = custom_ops.get((None, node.op_type))
    return factory


def convert_binary_operation(node, torch_op, op):
    """Pre-7 arithmetic operators carry explicit broadcast and axis attributes."""
    kwargs = extract_attributes(node)
    if kwargs.get("broadcast"):
        return LegacyBroadcast(torch_op, kwargs.get("dim"))
    return op


def convert_operations(
    onnx_graph, opset_version, batch_dim=0, enable_pruning=True, custom_ops=None
):
    """
    Convert onnx model operations. Yields onnx's operator_id, operator_name and
    converted pytorch operator.

    Parameters
    ----------
    onnx_graph: onnx.GraphProto
        Loaded onnx model's GraphProto.
    opset_version: int
        ONNX model's opset version.
    batch_dim: int
        Usually 0 for computer vision models and 1 for NLP models.
    enable_pruning: bool
        Track kept/pruned indices between different calls to forward pass.
    custom_ops: dict
        Converters for operators, normalized by normalize_custom_ops. They take
        precedence over the built-in converters.

    Returns
    -------
    iterator: (op_id, op_name, op)
    """
    weights = {tensor.name: tensor for tensor in onnx_graph.initializer}

    for i, node in enumerate(onnx_graph.node):
        # extract only useful inputs
        params = [weights[par_name] for par_name in node.input if par_name in weights]

        custom_factory = find_custom_op(custom_ops, node)
        if custom_factory is not None:
            op = CustomOperator(custom_factory(node), node.output)
        elif node.op_type == "Abs":
            op = OperatorWrapper(torch.abs)
        elif node.op_type == "Acos":
            op = OperatorWrapper(torch.acos)
        elif node.op_type == "Acosh":
            op = OperatorWrapper(torch.acosh)
        elif node.op_type == "Add":
            # feature_dim is 0 for CV models and 1 for NLP
            op = convert_binary_operation(
                node, torch.add, Add(feature_dim=batch_dim + 1)
            )
        elif node.op_type == "AffineGrid":
            op = AffineGrid(**extract_attributes(node))
        elif node.op_type == "And":
            op = OperatorWrapper(torch.logical_and)
        elif node.op_type == "ArgMax":
            op = ArgMax(**extract_attributes(node))
        elif node.op_type == "ArgMin":
            op = ArgMin(**extract_attributes(node))
        elif node.op_type == "Asin":
            op = OperatorWrapper(torch.asin)
        elif node.op_type == "Asinh":
            op = OperatorWrapper(torch.asinh)
        elif node.op_type == "Atan":
            op = OperatorWrapper(torch.atan)
        elif node.op_type == "Atanh":
            op = OperatorWrapper(torch.atanh)
        elif node.op_type == "Attention":
            op = Attention(num_outputs=len(node.output), **extract_attributes(node))
        elif node.op_type == "AveragePool":
            op = convert_layer(node, "AvgPool", opset_version=opset_version)
        elif node.op_type == "BatchNormalization":
            op = convert_batch_norm_layer(node, params=params)
        elif node.op_type == "Bernoulli":
            op = Bernoulli(**extract_attributes(node))
        elif node.op_type == "BitCast":
            op = BitCast(**extract_attributes(node))
        elif node.op_type == "BitShift":
            op = BitShift(**extract_attributes(node))
        elif node.op_type == "BitwiseAnd":
            op = OperatorWrapper(torch.bitwise_and)
        elif node.op_type == "BitwiseNot":
            op = OperatorWrapper(torch.bitwise_not)
        elif node.op_type == "BitwiseOr":
            op = OperatorWrapper(torch.bitwise_or)
        elif node.op_type == "BitwiseXor":
            op = OperatorWrapper(torch.bitwise_xor)
        elif node.op_type == "BlackmanWindow":
            op = BlackmanWindow(**extract_attributes(node))
        elif node.op_type == "Cast":
            op = Cast(**extract_attributes(node))
        elif node.op_type == "CastLike":
            op = CastLike()
        elif node.op_type == "CausalConvWithState":
            op = CausalConvWithState(**extract_attributes(node))
        elif node.op_type == "Ceil":
            op = OperatorWrapper(torch.ceil)
        elif node.op_type == "Celu":
            op = nn.CELU(**extract_attributes(node))
        elif node.op_type == "CenterCropPad":
            op = CenterCropPad(**extract_attributes(node))
        elif node.op_type == "Clip":
            op = Clip(**extract_attributes(node))
        elif node.op_type == "Col2Im":
            op = Col2Im(**extract_attributes(node))
        elif node.op_type == "Compress":
            op = Compress(**extract_attributes(node))
        elif node.op_type == "Concat":
            op = partial(torch.cat, **extract_attributes(node))
        elif node.op_type == "ConcatFromSequence":
            op = ConcatFromSequence(**extract_attributes(node))
        elif node.op_type == "Constant":
            op = Constant(**extract_attributes(node))
        elif node.op_type == "ConstantOfShape":
            op = ConstantOfShape(**extract_attributes(node))
        elif node.op_type == "Conv":
            op = convert_layer(node, "Conv", params)
        elif node.op_type == "ConvInteger":
            op = ConvInteger(**extract_attributes(node))
        elif node.op_type == "ConvTranspose":
            op = convert_layer(node, "ConvTranspose", params)
        elif node.op_type == "Cos":
            op = OperatorWrapper(torch.cos)
        elif node.op_type == "Cosh":
            op = OperatorWrapper(torch.cosh)
        elif node.op_type == "CumProd":
            op = CumProd(**extract_attributes(node))
        elif node.op_type == "CumSum":
            op = CumSum(**extract_attributes(node))
        elif node.op_type == "Det":
            op = OperatorWrapper(torch.det)
        elif node.op_type == "DeformConv":
            op = DeformConv(**extract_attributes(node))
        elif node.op_type == "DepthToSpace":
            op = DepthToSpace(**extract_attributes(node))
        elif node.op_type == "DequantizeLinear":
            op = DequantizeLinear(**extract_attributes(node))
        elif node.op_type == "DFT":
            op = DFT(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Div":
            op = convert_binary_operation(node, torch.div, Div())
        elif node.op_type == "Dropout":
            op = Dropout(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "DynamicQuantizeLinear":
            op = DynamicQuantizeLinear()
        elif node.op_type == "Einsum":
            op = Einsum(**extract_attributes(node))
        elif node.op_type == "Elu":
            op = nn.ELU(**extract_attributes(node))
        elif node.op_type == "Equal":
            op = OperatorWrapper(torch.eq)
        elif node.op_type == "Erf":
            op = OperatorWrapper(torch.erf)
        elif node.op_type == "Exp":
            op = OperatorWrapper(torch.exp)
        elif node.op_type == "EyeLike":
            op = EyeLike(**extract_attributes(node))
        elif node.op_type == "Expand":
            op = Expand()
        elif node.op_type == "Flatten":
            op = Flatten(**extract_attributes(node))
            op.feature_dim = batch_dim + 1  # Necessary for transformers
        elif node.op_type == "Floor":
            op = OperatorWrapper(torch.floor)
        elif node.op_type == "Gather":
            op = Gather(**extract_attributes(node))
        elif node.op_type == "GatherElements":
            op = GatherElements(**extract_attributes(node))
        elif node.op_type == "GatherND":
            op = GatherND(**extract_attributes(node))
        elif node.op_type == "Gelu":
            op = nn.GELU(**extract_attributes(node))
        elif node.op_type == "Gemm":
            op = convert_linear_layer(node, params)
        elif node.op_type == "GlobalAveragePool":
            op = GlobalAveragePool()
        elif node.op_type == "GlobalLpPool":
            op = GlobalLpPool(**extract_attributes(node))
        elif node.op_type == "GlobalMaxPool":
            op = GlobalMaxPool()
        elif node.op_type == "Greater":
            op = OperatorWrapper(torch.greater)
        elif node.op_type == "GreaterOrEqual":
            op = OperatorWrapper(torch.greater_equal)
        elif node.op_type == "GridSample":
            op = GridSample(**extract_attributes(node))
        elif node.op_type == "GroupNormalization":
            op = GroupNormalization(
                opset_version=opset_version, **extract_attributes(node)
            )
        elif node.op_type == "GRU":
            op = convert_gru_layer(node, weights)
        elif node.op_type == "HammingWindow":
            op = HammingWindow(**extract_attributes(node))
        elif node.op_type == "HannWindow":
            op = HannWindow(**extract_attributes(node))
        elif node.op_type == "Hardmax":
            op = Hardmax(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Identity":
            op = nn.Identity()
        elif node.op_type == "If":
            op = If(
                opset_version=opset_version,
                batch_dim=batch_dim,
                enable_pruning=enable_pruning,
                custom_ops=custom_ops,
                **extract_attributes(node),
            )
        elif node.op_type == "ImageDecoder":
            op = ImageDecoder(**extract_attributes(node))
        elif node.op_type == "InstanceNormalization":
            op = convert_instance_norm_layer(node, params=params)
        elif node.op_type == "IsInf":
            op = IsInf(**extract_attributes(node))
        elif node.op_type == "IsNaN":
            op = OperatorWrapper(torch.isnan)
        elif node.op_type == "LayerNormalization":
            op = LayerNorm(**extract_attributes(node))
        elif node.op_type == "LeakyRelu":
            op = nn.LeakyReLU(**extract_attributes(node))
        elif node.op_type == "Less":
            op = OperatorWrapper(torch.less)
        elif node.op_type == "LessOrEqual":
            op = OperatorWrapper(torch.less_equal)
        elif node.op_type == "LRN":
            op = LRN(**extract_attributes(node))
        elif node.op_type == "LinearAttention":
            op = LinearAttention(**extract_attributes(node))
        elif node.op_type == "Log":
            op = OperatorWrapper(torch.log)
        elif node.op_type == "Loop":
            op = Loop(
                opset_version=opset_version,
                batch_dim=batch_dim,
                enable_pruning=enable_pruning,
                custom_ops=custom_ops,
                **extract_attributes(node),
            )
        elif node.op_type == "LpNormalization":
            op = LpNormalization(**extract_attributes(node))
        elif node.op_type == "LpPool":
            op = LpPool(**extract_attributes(node))
        elif node.op_type == "LSTM":
            op = convert_lstm_layer(node, weights)
        elif node.op_type == "MatMul":
            if params:
                weight = torch.tensor(numpy_helper.to_array(params[0]))
                op = nn.Linear(weight.shape[0], weight.shape[1], bias=False)
                op.weight.data = weight.t()

                # check if next node Add to add bias (if there is another node)
                if i + 1 < len(onnx_graph.node):
                    next_node = onnx_graph.node[i + 1]
                    next_params = [
                        weights[par_name]
                        for par_name in next_node.input
                        if par_name in weights
                    ]
                    if (
                        next_params
                        and next_node.op_type == "Add"
                        # Only fold a standard Add: a custom one has to go to
                        # its own converter.
                        and next_node.domain in DEFAULT_DOMAINS
                        and find_custom_op(custom_ops, next_node) is None
                        # The Add has to consume this MatMul, and nothing else
                        # may need the unbiased product, or folding the bias in
                        # would drop a value the graph still reads.
                        and node.output[0] in next_node.input
                        and _is_only_consumer(onnx_graph, node.output[0], i + 1)
                    ):
                        bias = torch.tensor(numpy_helper.to_array(next_params[0]))
                        op.bias = nn.Parameter(bias)
                        node.output.pop()
                        node.output.extend(next_node.output)
                        onnx_graph.node.pop(i + 1)  # remove next node
            else:
                op = MatMul()
        elif node.op_type == "MatMulInteger":
            op = MatMulInteger()
        elif node.op_type == "Max":
            op = Max()
        elif node.op_type == "MaxPool":
            op = convert_layer(node, "MaxPool")
        elif node.op_type == "MaxRoiPool":
            op = MaxRoiPool(**extract_attributes(node))
        elif node.op_type == "MaxUnpool":
            op = MaxUnpool(**extract_attributes(node))
        elif node.op_type == "Mean":
            op = Mean()
        elif node.op_type == "MeanVarianceNormalization":
            op = MeanVarianceNormalization(**extract_attributes(node))
        elif node.op_type == "MelWeightMatrix":
            op = MelWeightMatrix(**extract_attributes(node))
        elif node.op_type == "Min":
            op = Min()
        elif node.op_type == "Mish":
            op = nn.Mish()
        elif node.op_type == "Mod":
            op = Mod(**extract_attributes(node))
        elif node.op_type == "Mul":
            op = convert_binary_operation(node, torch.mul, OperatorWrapper(torch.mul))
        elif node.op_type == "Multinomial":
            op = Multinomial(**extract_attributes(node))
        elif node.op_type == "Neg":
            op = OperatorWrapper(torch.neg)
        elif node.op_type == "NegativeLogLikelihoodLoss":
            op = NegativeLogLikelihoodLoss(**extract_attributes(node))
        elif node.op_type == "NonMaxSuppression":
            op = NonMaxSuppression(**extract_attributes(node))
        elif node.op_type == "NonZero":
            op = NonZero()
        elif node.op_type == "Not":
            op = OperatorWrapper(torch.logical_not)
        elif node.op_type == "OneHot":
            op = OneHot(**extract_attributes(node))
        elif node.op_type == "Optional":
            op = Optional(**extract_attributes(node))
        elif node.op_type == "OptionalGetElement":
            op = OptionalGetElement()
        elif node.op_type == "OptionalHasElement":
            op = OptionalHasElement()
        elif node.op_type == "Or":
            op = OperatorWrapper(torch.logical_or)
        elif node.op_type == "Pad":
            op = Pad(**extract_attributes(node))
        elif node.op_type == "Pow":
            op = OperatorWrapper(torch.pow)
        elif node.op_type == "PRelu":
            op = PRelu()
        elif node.op_type == "QLinearConv":
            op = QLinearConv(**extract_attributes(node))
        elif node.op_type == "QLinearMatMul":
            op = QLinearMatMul()
        elif node.op_type == "QuantizeLinear":
            op = QuantizeLinear(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Range":
            op = Range()
        elif node.op_type == "RandomNormal":
            op = RandomNormal(**extract_attributes(node))
        elif node.op_type == "RandomNormalLike":
            op = RandomNormalLike(**extract_attributes(node))
        elif node.op_type == "RandomUniform":
            op = RandomUniform(**extract_attributes(node))
        elif node.op_type == "RandomUniformLike":
            op = RandomUniformLike(**extract_attributes(node))
        elif node.op_type == "Reciprocal":
            op = OperatorWrapper(torch.reciprocal)
        elif node.op_type == "ReduceL1":
            op = ReduceL1(**extract_attributes(node))
        elif node.op_type == "ReduceLogSum":
            op = ReduceLogSum(**extract_attributes(node))
        elif node.op_type == "ReduceLogSumExp":
            op = ReduceLogSumExp(**extract_attributes(node))
        elif node.op_type == "ReduceMax":
            op = ReduceMax(**extract_attributes(node))
        elif node.op_type == "ReduceMean":
            op = ReduceMean(**extract_attributes(node))
        elif node.op_type == "ReduceMin":
            op = ReduceMin(**extract_attributes(node))
        elif node.op_type == "ReduceProd":
            op = ReduceProd(**extract_attributes(node))
        elif node.op_type == "ReduceSum":
            op = ReduceSum(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "ReduceSumSquare":
            op = ReduceSumSquare(
                opset_version=opset_version, **extract_attributes(node)
            )
        elif node.op_type == "ReduceL2":
            op = ReduceL2(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "RegexFullMatch":
            op = RegexFullMatch(**extract_attributes(node))
        elif node.op_type == "Relu":
            # Not in place: the input may feed other nodes as well.
            op = nn.ReLU()
        elif node.op_type == "Reshape":
            kwargs = extract_attributes(node)
            shape = (
                list(filter(lambda x: x.name == node.input[1], onnx_graph.initializer))
                if len(node.input) > 1
                else []
            )
            if shape:
                shape = np.copy(numpy_helper.to_array(shape[0]))
            else:
                # Before opset 5 the target shape is an attribute
                shape = kwargs.get("shape")
            op = Reshape(enable_pruning, shape, allowzero=kwargs.get("allowzero", 0))
        elif node.op_type == "Resize":
            op = Resize(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "ReverseSequence":
            op = ReverseSequence(**extract_attributes(node))
        elif node.op_type == "RMSNormalization":
            op = RMSNormalization(**extract_attributes(node))
        elif node.op_type == "RNN":
            op = convert_rnn_layer(node, weights)
        elif node.op_type == "RoiAlign":
            op = RoiAlign(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "RotaryEmbedding":
            op = RotaryEmbedding(**extract_attributes(node))
        elif node.op_type == "Round":
            op = OperatorWrapper(torch.round)
        elif node.op_type == "Scan":
            op = Scan(
                opset_version=opset_version,
                batch_dim=batch_dim,
                enable_pruning=enable_pruning,
                custom_ops=custom_ops,
                **extract_attributes(node),
            )
        elif node.op_type == "Scatter":
            op = Scatter(**extract_attributes(node))
        elif node.op_type == "ScatterElements":
            op = ScatterElements(**extract_attributes(node))
        elif node.op_type == "ScatterND":
            op = ScatterND(**extract_attributes(node))
        elif node.op_type == "Selu":
            op = Selu(**extract_attributes(node))
        elif node.op_type == "SequenceAt":
            op = SequenceAt()
        elif node.op_type == "SequenceConstruct":
            op = SequenceConstruct()
        elif node.op_type == "SequenceEmpty":
            op = SequenceEmpty(**extract_attributes(node))
        elif node.op_type == "SequenceErase":
            op = SequenceErase()
        elif node.op_type == "SequenceInsert":
            op = SequenceInsert()
        elif node.op_type == "SequenceLength":
            op = SequenceLength()
        elif node.op_type == "SequenceMap":
            op = SequenceMap(
                opset_version=opset_version,
                batch_dim=batch_dim,
                enable_pruning=enable_pruning,
                custom_ops=custom_ops,
                **extract_attributes(node),
            )
        elif node.op_type == "Shape":
            op = Shape(**extract_attributes(node))
        elif node.op_type == "Sigmoid":
            op = nn.Sigmoid()
        elif node.op_type == "HardSigmoid":
            op = Hardsigmoid(**extract_attributes(node))
        elif node.op_type == "HardSwish":
            op = nn.Hardswish()
        elif node.op_type == "Sign":
            op = OperatorWrapper(torch.sign)
        elif node.op_type == "Sin":
            op = OperatorWrapper(torch.sin)
        elif node.op_type == "Sinh":
            op = OperatorWrapper(torch.sinh)
        elif node.op_type == "Shrink":
            op = Shrink(**extract_attributes(node))
        elif node.op_type == "Size":
            op = Size()
        elif node.op_type == "Slice":
            op = Slice(**extract_attributes(node))
        elif node.op_type == "Softmax":
            op = Softmax(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "LogSoftmax":
            op = LogSoftmax(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Softplus":
            # ONNX Softplus has no attributes: y = ln(exp(x) + 1)
            # PyTorch Softplus with beta=1 matches ONNX spec
            op = nn.Softplus(beta=1)
        elif node.op_type == "Softsign":
            # ONNX Softsign has no attributes: y = x / (1 + |x|)
            op = nn.Softsign()
        elif node.op_type == "SoftmaxCrossEntropyLoss":
            op = SoftmaxCrossEntropyLoss(**extract_attributes(node))
        elif node.op_type == "SpaceToDepth":
            op = SpaceToDepth(**extract_attributes(node))
        elif node.op_type == "Split":
            kwargs = extract_attributes(node)
            # if the split_size_or_sections is not in node attributes,
            # the number_of_splits becomes the number of node outputs
            if "split_size_or_sections" not in kwargs:
                kwargs.setdefault("number_of_splits", len(node.output))
            op = Split(enable_pruning, **kwargs)
        elif node.op_type == "SplitToSequence":
            op = SplitToSequence(**extract_attributes(node))
        elif node.op_type == "Sqrt":
            op = OperatorWrapper(torch.sqrt)
        elif node.op_type == "Squeeze":
            op = Squeeze(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "STFT":
            op = STFT(**extract_attributes(node))
        elif node.op_type == "StringConcat":
            op = StringConcat()
        elif node.op_type == "StringNormalizer":
            op = StringNormalizer(**extract_attributes(node))
        elif node.op_type == "StringSplit":
            op = StringSplit(**extract_attributes(node))
        elif node.op_type == "Sub":
            op = convert_binary_operation(node, torch.sub, OperatorWrapper(torch.sub))
        elif node.op_type == "Sum":
            op = Sum()
        elif node.op_type == "SwiGLU":
            op = SwiGLU(**extract_attributes(node))
        elif node.op_type == "Swish":
            op = Swish(**extract_attributes(node))
        elif node.op_type == "Tan":
            op = OperatorWrapper(torch.tan)
        elif node.op_type == "Tanh":
            op = OperatorWrapper(torch.tanh)
        elif node.op_type == "TensorScatter":
            op = TensorScatter(**extract_attributes(node))
        elif node.op_type == "TfIdfVectorizer":
            op = TfIdfVectorizer(**extract_attributes(node))
        elif node.op_type == "ThresholdedRelu":
            op = ThresholdedRelu(**extract_attributes(node))
        elif node.op_type == "Tile":
            op = Tile()
        elif node.op_type == "TopK":
            op = TopK(**extract_attributes(node))
        elif node.op_type == "Transpose":
            op = Transpose(**extract_attributes(node))
        elif node.op_type == "Trilu":
            op = Trilu(**extract_attributes(node))
        elif node.op_type == "Unique":
            op = Unique(**extract_attributes(node))
        elif node.op_type == "Unsqueeze":
            op = Unsqueeze(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Upsample":
            op = Upsample(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Xor":
            op = OperatorWrapper(torch.logical_xor)
        elif node.op_type == "Where":
            op = Where()
        else:
            # Never resolve an unknown op_type by name (e.g. getattr(torch, ...)):
            # the model file would choose which function runs. See custom_ops.
            raise NotImplementedError(
                "Conversion not implemented for op_type={!r} (domain={!r}). "
                "Pass a converter with ConvertModel(..., custom_ops=...).".format(
                    node.op_type, node.domain
                )
            )

        op_name = "{}_{}".format(node.op_type, node.output[0])
        op_id = node.output[0]
        yield op_id, op_name, op
