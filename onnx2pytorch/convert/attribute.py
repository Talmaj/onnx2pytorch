import warnings

import numpy as np
import onnx
from onnx import numpy_helper

from onnx2pytorch.utils import (
    extract_padding_params_for_conv_layer,
    extract_padding_params,
)

TENSOR_PROTO_MAPPING = dict([i[::-1] for i in onnx.TensorProto.DataType.items()])

AttributeType = dict(
    UNDEFINED=0,
    FLOAT=1,
    INT=2,
    STRING=3,
    TENSOR=4,
    GRAPH=5,
    FLOATS=6,
    INTS=7,
    STRINGS=8,
    TENSORS=9,
    GRAPHS=10,
    SPARSE_TENSOR=11,
    SPARSE_TENSORS=12,
    TYPE_PROTO=13,
    TYPE_PROTOS=14,
)


def extract_attr_values(attr):
    """Extract onnx attribute values."""
    if attr.type == AttributeType["INT"]:
        value = attr.i
    elif attr.type == AttributeType["FLOAT"]:
        value = attr.f
    elif attr.type == AttributeType["INTS"]:
        value = tuple(attr.ints)
    elif attr.type == AttributeType["FLOATS"]:
        value = tuple(attr.floats)
    elif attr.type == AttributeType["TENSOR"]:
        value = numpy_helper.to_array(attr.t)
    elif attr.type == AttributeType["STRING"]:
        value = attr.s.decode()
    elif attr.type == AttributeType["GRAPH"]:
        value = attr.g
    elif attr.type == AttributeType["STRINGS"]:
        value = tuple(s.decode() for s in attr.strings)
    elif attr.type == AttributeType["TENSORS"]:
        value = tuple(numpy_helper.to_array(t) for t in attr.tensors)
    elif attr.type == AttributeType["GRAPHS"]:
        value = tuple(attr.graphs)
    elif attr.type == AttributeType["SPARSE_TENSOR"]:
        value = attr.sparse_tensor
    elif attr.type == AttributeType["SPARSE_TENSORS"]:
        value = tuple(attr.sparse_tensors)
    elif attr.type == AttributeType["TYPE_PROTO"]:
        value = attr.tp
    elif attr.type == AttributeType["TYPE_PROTOS"]:
        value = tuple(attr.type_protos)
    else:
        raise NotImplementedError(
            "Extraction of attribute type {} not implemented.".format(attr.type)
        )
    return value


def extract_attributes(node):
    """Extract onnx attributes. Map onnx feature naming to pytorch."""
    kwargs = {}
    for attr in node.attribute:
        if attr.name == "activation":
            kwargs["activation"] = extract_attr_values(attr)
        elif attr.name == "activation_alpha":
            kwargs["activation_alpha"] = extract_attr_values(attr)
        elif attr.name == "activation_beta":
            kwargs["activation_beta"] = extract_attr_values(attr)
        elif attr.name == "activations":
            kwargs["activations"] = extract_attr_values(attr)
        elif attr.name == "allowzero":
            kwargs["allowzero"] = extract_attr_values(attr)
        elif attr.name == "alpha":
            if node.op_type == "LeakyRelu":
                kwargs["negative_slope"] = extract_attr_values(attr)
            elif node.op_type in (
                "Celu",
                "Elu",
                "Selu",
                "SwiGLU",
                "Swish",
                "ThresholdedRelu",
            ):
                kwargs["alpha"] = extract_attr_values(attr)
            elif node.op_type in ("HardSigmoid", "LRN"):
                kwargs["alpha"] = extract_attr_values(attr)
            else:
                kwargs["weight_multiplier"] = extract_attr_values(attr)
        elif attr.name == "align_corners":
            kwargs["align_corners"] = extract_attr_values(attr)
        elif attr.name == "approximate":
            kwargs["approximate"] = extract_attr_values(attr)
        elif attr.name == "auto_pad":
            value = extract_attr_values(attr)
            if value == "NOTSET":
                # NOTSET means explicit padding is used, don't add to kwargs
                pass
            elif value in ("VALID", "SAME_UPPER", "SAME_LOWER"):
                kwargs["auto_pad"] = value
            else:
                raise NotImplementedError(
                    "auto_pad={} functionality not implemented.".format(value)
                )
        elif attr.name == "axis" and node.op_type == "Flatten":
            kwargs["start_dim"] = extract_attr_values(attr)
        elif attr.name == "axis" and node.op_type in ("LayerNormalization", "TopK"):
            kwargs["axis"] = extract_attr_values(attr)
        elif attr.name == "axis" or attr.name == "axes":
            v = extract_attr_values(attr)
            if isinstance(v, (tuple, list)) and len(v) == 1:
                kwargs["dim"] = v[0]
            else:
                kwargs["dim"] = v
        elif attr.name == "batch_axis":
            kwargs["batch_axis"] = extract_attr_values(attr)
        elif attr.name == "beta":
            if node.op_type in ("HardSigmoid", "LRN"):
                kwargs["beta"] = extract_attr_values(attr)
            else:
                kwargs["bias_multiplier"] = extract_attr_values(attr)
        elif attr.name == "bias" and node.op_type in ("LRN", "Shrink"):
            kwargs["bias"] = extract_attr_values(attr)
        elif attr.name == "batch_dims":
            kwargs["batch_dims"] = extract_attr_values(attr)
        elif attr.name == "block_size":
            kwargs["block_size"] = extract_attr_values(attr)
        elif attr.name == "blocksize":
            kwargs["blocksize"] = extract_attr_values(attr)
        elif attr.name == "body":
            kwargs["body"] = extract_attr_values(attr)
        elif attr.name == "broadcast":
            if node.op_type != "Gemm":
                # Gemm's legacy broadcast attribute is implied by numpy semantics
                kwargs["broadcast"] = extract_attr_values(attr)
        elif attr.name == "case_change_action":
            kwargs["case_change_action"] = extract_attr_values(attr)
        elif attr.name == "ceil_mode":
            kwargs["ceil_mode"] = bool(extract_attr_values(attr))
        elif attr.name == "center_point_box":
            kwargs["center_point_box"] = extract_attr_values(attr)
        elif attr.name == "chunk_size":
            kwargs["chunk_size"] = extract_attr_values(attr)
        elif attr.name == "clip":
            kwargs["clip"] = extract_attr_values(attr)
        elif attr.name == "consumed_inputs":
            # Dead opset-1 hint about in-place inputs, carries no semantics
            pass
        elif attr.name == "coordinate_transformation_mode":
            arg = extract_attr_values(attr)
            if node.op_type == "RoiAlign":
                kwargs["coordinate_transformation_mode"] = arg
            elif arg == "align_corners":
                kwargs["align_corners"] = True
            else:
                warnings.warn(
                    "Pytorch's interpolate uses no coordinate_transformation_mode={}. "
                    "Result might differ.".format(arg)
                )
        elif attr.name == "count_include_pad":
            kwargs["count_include_pad"] = bool(extract_attr_values(attr))
        elif attr.name == "delimiter":
            kwargs["delimiter"] = extract_attr_values(attr)
        elif attr.name == "detect_negative":
            kwargs["detect_negative"] = extract_attr_values(attr)
        elif attr.name == "detect_positive":
            kwargs["detect_positive"] = extract_attr_values(attr)
        elif attr.name == "dilations":
            kwargs["dilation"] = extract_attr_values(attr)
        elif attr.name == "direction":
            kwargs["direction"] = extract_attr_values(attr)
        elif attr.name == "dtype":
            kwargs["dtype"] = extract_attr_values(attr)
        elif attr.name == "else_branch":
            kwargs["else_branch"] = extract_attr_values(attr)
        elif attr.name == "end":
            kwargs["end"] = extract_attr_values(attr)
        elif attr.name == "ends":
            kwargs["ends"] = extract_attr_values(attr)
        elif attr.name == "equation":
            kwargs["equation"] = extract_attr_values(attr)
        elif attr.name == "epsilon":
            kwargs["eps"] = extract_attr_values(attr)
        elif attr.name == "exclusive":
            kwargs["exclusive"] = extract_attr_values(attr)
        elif attr.name == "fmod":
            kwargs["fmod"] = extract_attr_values(attr)
        elif attr.name == "gamma":
            kwargs["gamma"] = extract_attr_values(attr)
        elif attr.name == "group":
            kwargs["groups"] = extract_attr_values(attr)
        elif attr.name == "hidden_size":
            kwargs["hidden_size"] = extract_attr_values(attr)
        elif attr.name == "height_scale":
            kwargs["height_scale"] = extract_attr_values(attr)
        elif attr.name == "high":
            kwargs["high"] = extract_attr_values(attr)
        elif attr.name == "ignore_index":
            kwargs["ignore_index"] = extract_attr_values(attr)
        elif attr.name == "input_forget":
            kwargs["input_forget"] = extract_attr_values(attr)
        elif attr.name == "interleaved":
            kwargs["interleaved"] = extract_attr_values(attr)
        elif attr.name == "inverse":
            kwargs["inverse"] = extract_attr_values(attr)
        elif attr.name == "is_case_sensitive":
            kwargs["is_case_sensitive"] = extract_attr_values(attr)
        elif attr.name == "is_test":
            # The converter always runs in inference mode
            pass
        elif attr.name == "is_causal":
            kwargs["is_causal"] = extract_attr_values(attr)
        elif attr.name == "k":
            kwargs["k"] = extract_attr_values(attr)
        elif attr.name == "kv_num_heads":
            kwargs["kv_num_heads"] = extract_attr_values(attr)
        elif attr.name == "keepdims":
            kwargs["keepdim"] = bool(extract_attr_values(attr))
        elif attr.name == "kernel_shape":
            kwargs["kernel_size"] = extract_attr_values(attr)
        elif attr.name == "lambd":
            kwargs["lambd"] = extract_attr_values(attr)
        elif attr.name == "largest":
            kwargs["largest"] = extract_attr_values(attr)
        elif attr.name == "layout":
            kwargs["layout"] = extract_attr_values(attr)
        elif attr.name == "linear_before_reset":
            kwargs["linear_before_reset"] = extract_attr_values(attr)
        elif attr.name == "locale":
            kwargs["locale"] = extract_attr_values(attr)
        elif attr.name == "low":
            kwargs["low"] = extract_attr_values(attr)
        elif attr.name == "max_gram_length":
            kwargs["max_gram_length"] = extract_attr_values(attr)
        elif attr.name == "maxsplit":
            kwargs["maxsplit"] = extract_attr_values(attr)
        elif attr.name == "max_skip_count":
            kwargs["max_skip_count"] = extract_attr_values(attr)
        elif attr.name == "min_gram_length":
            kwargs["min_gram_length"] = extract_attr_values(attr)
        elif attr.name == "ngram_counts":
            kwargs["ngram_counts"] = extract_attr_values(attr)
        elif attr.name == "ngram_indexes":
            kwargs["ngram_indexes"] = extract_attr_values(attr)
        elif attr.name == "pool_int64s":
            kwargs["pool_int64s"] = extract_attr_values(attr)
        elif attr.name == "pool_strings":
            kwargs["pool_strings"] = extract_attr_values(attr)
        elif attr.name == "width_scale":
            kwargs["width_scale"] = extract_attr_values(attr)
        elif attr.name == "weights":
            kwargs["weights"] = extract_attr_values(attr)
        elif attr.name == "max":
            kwargs["max"] = extract_attr_values(attr)
        elif attr.name == "mean":
            kwargs["mean"] = extract_attr_values(attr)
        elif attr.name == "min":
            kwargs["min"] = extract_attr_values(attr)
        elif attr.name == "mode":
            kwargs["mode"] = extract_attr_values(attr)
        elif attr.name == "momentum":
            kwargs["momentum"] = extract_attr_values(attr)
        elif attr.name == "new_axis":
            kwargs["new_axis"] = extract_attr_values(attr)
        elif attr.name == "noop_with_empty_axes":
            kwargs["noop_with_empty_axes"] = extract_attr_values(attr)
        elif attr.name == "num_groups":
            kwargs["num_groups"] = extract_attr_values(attr)
        elif attr.name == "num_heads":
            kwargs["num_heads"] = extract_attr_values(attr)
        elif attr.name == "num_outputs" and node.op_type == "Split":
            kwargs["number_of_splits"] = extract_attr_values(attr)
        elif attr.name == "num_scan_inputs":
            kwargs["num_scan_inputs"] = extract_attr_values(attr)
        elif attr.name == "offset_group":
            kwargs["offset_group"] = extract_attr_values(attr)
        elif attr.name == "output_height":
            kwargs["output_height"] = extract_attr_values(attr)
        elif attr.name == "output_width":
            kwargs["output_width"] = extract_attr_values(attr)
        elif attr.name == "onesided":
            kwargs["onesided"] = extract_attr_values(attr)
        elif attr.name == "output_datatype":
            kwargs["output_datatype"] = extract_attr_values(attr)
        elif attr.name == "output_dtype":
            kwargs["output_dtype"] = extract_attr_values(attr)
        elif attr.name == "output_shape" and node.op_type == "ConvTranspose":
            kwargs["output_shape"] = extract_attr_values(attr)
        elif attr.name == "p":
            kwargs["p"] = extract_attr_values(attr)
        elif attr.name == "padding_mode":
            kwargs["padding_mode"] = extract_attr_values(attr)
        elif attr.name == "output_sequence":
            # Legacy LSTM hint, the node's output list already says what is wanted
            pass
        elif attr.name == "pattern":
            kwargs["pattern"] = extract_attr_values(attr)
        elif attr.name == "paddings" and node.op_type == "Pad":
            # Opset 1 spelling of the pads attribute
            kwargs["padding"] = extract_padding_params(extract_attr_values(attr))
        elif attr.name == "pads":
            params = extract_attr_values(attr)
            if node.op_type == "Pad":
                kwargs["padding"] = extract_padding_params(params)
            elif node.op_type == "ConvTranspose":
                # ConvTranspose crops its output instead of padding its input
                kwargs["pads"] = params
            else:
                # Works for Conv, MaxPooling and other layers from convert_layer func
                kwargs["padding"] = extract_padding_params_for_conv_layer(
                    params,
                    # MaxPool ignores the pads, the others treat them as zeros
                    value=float("-inf") if node.op_type == "MaxPool" else 0,
                )
        elif attr.name == "pixel_format":
            kwargs["pixel_format"] = extract_attr_values(attr)
        elif attr.name == "pooled_shape":
            kwargs["pooled_shape"] = extract_attr_values(attr)
        elif attr.name == "periodic":
            kwargs["periodic"] = extract_attr_values(attr)
        elif attr.name == "perm":
            kwargs["dims"] = extract_attr_values(attr)
        elif attr.name == "precision" and node.op_type == "QuantizeLinear":
            kwargs["precision"] = extract_attr_values(attr)
        elif attr.name == "q_num_heads":
            kwargs["q_num_heads"] = extract_attr_values(attr)
        elif attr.name == "qk_matmul_output_mode":
            kwargs["qk_matmul_output_mode"] = extract_attr_values(attr)
        elif attr.name == "ratio":
            kwargs["ratio"] = extract_attr_values(attr)
        elif attr.name == "reduction":
            kwargs["reduction"] = extract_attr_values(attr)
        elif attr.name == "repeats":
            kwargs["repeats"] = extract_attr_values(attr)
        elif attr.name == "reverse":
            kwargs["reverse"] = extract_attr_values(attr)
        elif attr.name == "rotary_embedding_dim":
            kwargs["rotary_embedding_dim"] = extract_attr_values(attr)
        elif attr.name == "sample_size":
            kwargs["sample_size"] = extract_attr_values(attr)
        elif attr.name == "sampling_ratio":
            kwargs["sampling_ratio"] = extract_attr_values(attr)
        elif attr.name == "size" and node.op_type == "LRN":
            kwargs["size"] = extract_attr_values(attr)
        elif attr.name == "saturate":
            kwargs["saturate"] = extract_attr_values(attr)
        elif attr.name == "scale":
            kwargs["scale"] = extract_attr_values(attr)
        elif attr.name == "scales":
            kwargs["scales"] = extract_attr_values(attr)
        elif attr.name in (
            "scan_input_axes",
            "scan_input_directions",
            "scan_output_axes",
            "scan_output_directions",
        ):
            kwargs[attr.name] = extract_attr_values(attr)
        elif attr.name == "seed":
            kwargs["seed"] = extract_attr_values(attr)
        elif attr.name == "select_last_index":
            kwargs["select_last_index"] = extract_attr_values(attr)
        elif attr.name == "softcap":
            kwargs["softcap"] = extract_attr_values(attr)
        elif attr.name == "softmax_precision":
            kwargs["softmax_precision"] = extract_attr_values(attr)
        elif attr.name == "shape":
            kwargs["shape"] = extract_attr_values(attr)
        elif attr.name == "sorted":
            kwargs["sorted"] = extract_attr_values(attr)
        elif attr.name == "sparse_value":
            kwargs["constant"] = extract_attr_values(attr)
        elif attr.name == "spatial_scale":
            kwargs["spatial_scale"] = extract_attr_values(attr)
        elif attr.name == "spatial":
            kwargs["spatial"] = extract_attr_values(attr)  # Batch norm parameter
        elif attr.name == "split":
            kwargs["split_size_or_sections"] = extract_attr_values(attr)
        elif attr.name == "stash_type":
            kwargs["stash_type"] = extract_attr_values(attr)
        elif attr.name == "stopwords":
            kwargs["stopwords"] = extract_attr_values(attr)
        elif attr.name == "storage_order":
            kwargs["storage_order"] = extract_attr_values(attr)
        elif attr.name == "strides":
            kwargs["stride"] = extract_attr_values(attr)
        elif attr.name == "start":
            kwargs["start"] = extract_attr_values(attr)
        elif attr.name == "starts":
            kwargs["starts"] = extract_attr_values(attr)
        elif attr.name == "then_branch":
            kwargs["then_branch"] = extract_attr_values(attr)
        elif attr.name == "time_axis":
            kwargs["time_axis"] = extract_attr_values(attr)
        elif attr.name == "to":
            kwargs["dtype"] = TENSOR_PROTO_MAPPING[extract_attr_values(attr)].lower()
        elif attr.name == "type":
            kwargs["type"] = extract_attr_values(attr)
        elif attr.name == "transB":
            kwargs["transpose_weight"] = not extract_attr_values(attr)
        elif attr.name == "transA":
            kwargs["transpose_activation"] = bool(extract_attr_values(attr))
        elif attr.name == "update_rule":
            kwargs["update_rule"] = extract_attr_values(attr)
        elif attr.name == "upper":
            kwargs["upper"] = extract_attr_values(attr)
        elif attr.name == "value" and node.op_type == "Pad":
            kwargs["value"] = extract_attr_values(attr)
        elif attr.name == "value":
            kwargs["constant"] = extract_attr_values(attr)
        elif attr.name in ("value_float", "value_floats"):
            # The spelled out attributes carry a type, python floats do not
            kwargs["constant"] = np.array(extract_attr_values(attr), dtype=np.float32)
        elif attr.name in ("value_int", "value_ints"):
            kwargs["constant"] = np.array(extract_attr_values(attr), dtype=np.int64)
        elif attr.name == "value_string":
            kwargs["constant"] = extract_attr_values(attr)
        elif attr.name == "value_strings":
            kwargs["constant"] = extract_attr_values(attr)
        elif attr.name == "output_padding":
            kwargs["output_padding"] = extract_attr_values(attr)
        elif node.op_type == "Resize":
            # These parameters are not used, warn in Resize operator
            kwargs[attr.name] = extract_attr_values(attr)
        else:
            raise NotImplementedError(
                "Extraction of attribute {} not implemented.".format(attr.name)
            )
    return kwargs
