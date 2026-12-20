from collections import defaultdict
from copy import deepcopy
from functools import partial
import warnings

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn
from torch.jit import TracerWarning
from torch.nn.modules.linear import Identity

from onnx2pytorch.constants import (
    COMPOSITE_LAYERS,
    MULTIOUTPUT_LAYERS,
    STANDARD_LAYERS,
)
from onnx2pytorch.convert.debug import debug_model_conversion
from onnx2pytorch.convert.operations import (
    DEFAULT_DOMAINS,
    convert_operations,
    normalize_custom_ops,
    get_buffer_name,
    get_init_parameter,
    Loop,
    SubgraphOperator,
)
from onnx2pytorch.utils import (
    get_inputs_names,
    get_outputs_names,
    resolve_omitted_inputs,
    OMITTED_INPUT,
)


SUBGRAPH_MODULES = (Loop, SubgraphOperator)


def get_opset_version(onnx_model, known_domains=()):
    """Look up the version the model imports for the default ONNX domain."""
    versions = {imp.domain: imp.version for imp in onnx_model.opset_import}
    for domain in DEFAULT_DOMAINS:
        if domain in versions:
            unknown = sorted(set(versions) - set(DEFAULT_DOMAINS) - set(known_domains))
            if unknown:
                warnings.warn(
                    "Model imports domains that are not understood: {}.".format(
                        ", ".join(unknown)
                    )
                )
            return versions[domain]
    raise ValueError(
        "Model does not import the default ONNX domain. Imported domains: {}.".format(
            ", ".join(repr(d) for d in versions) or "none"
        )
    )


def compute_activation_dependencies(onnx_graph, model, mapping):
    """
    Compute activation dependencies, mapping each node to its dependents.

    Parameters
    ----------
    onnx_graph: onnx.GraphProto
        ONNX graph.
    model: onnx2pytorch.ConvertModel
        Module which contains converted submodules.
    mapping: dict
        Dictionary mapping from node name to name of submodule.

    Returns
    -------
    needed_by: dict
        Dictionary mapping from node name to names of its dependents.
    """
    needed_by = defaultdict(set)
    for node in onnx_graph.node:
        out_op_id = node.output[0]
        for in_op_id in node.input:
            needed_by[in_op_id].add(out_op_id)
        # Go by the converted module, not node.op_type: a custom_ops converter
        # may handle a node named If, Loop, Scan or SequenceMap.
        l1 = getattr(model, mapping[out_op_id])
        if not isinstance(l1, SUBGRAPH_MODULES):
            continue
        # Look at nodes in the subgraph(s)
        for body_l1, mapping_l1 in l1.subgraph_mappings:
            for node_l1 in body_l1.node:
                for in_op_id in node_l1.input:
                    # Treating node (outer loop) as dependent, not node_l1
                    needed_by[in_op_id].add(out_op_id)
                l2 = getattr(l1, mapping_l1[node_l1.output[0]])
                if not isinstance(l2, SUBGRAPH_MODULES):
                    continue
                for body_l2, mapping_l2 in l2.subgraph_mappings:
                    for node_l2 in body_l2.node:
                        for in_op_id in node_l2.input:
                            # Treating node (outer loop) as dependent
                            needed_by[in_op_id].add(out_op_id)
                        l3 = getattr(l2, mapping_l2[node_l2.output[0]])
                        if isinstance(l3, SUBGRAPH_MODULES):
                            # TODO: make this recursive for nested loops
                            raise NotImplementedError(
                                "Activation garbage collection not implemented "
                                "for >2 nested loops."
                            )
    needed_by.default_factory = None
    return needed_by


class ConvertModel(nn.Module):
    def __init__(
        self,
        onnx_model: onnx.ModelProto,
        batch_dim=0,
        experimental=False,
        debug=False,
        enable_pruning=False,
        custom_ops=None,
    ):
        """
        Convert onnx model to pytorch.

        Parameters
        ----------
        onnx_model: onnx.ModelProto
            Loaded onnx model.
        batch_dim: int
            Dimension of the batch.
        experimental: bool
            At the moment it does not do anything anymore. Default: False
        debug: bool
            Compare every activation against onnxruntime during the forward pass.
        enable_pruning: bool
            Track kept/pruned indices between different calls to forward pass.
        custom_ops: dict
            Converters for operators without a built-in one, or to replace a
            built-in one (which warns). Keys are an op_type, matching any
            domain, or a (domain, op_type) tuple. Values are callables taking
            the onnx.NodeProto and returning an nn.Module or callable. It is
            called with the node's inputs in ONNX order and returns one value,
            or a sequence with one value per output if the node has several.

        Returns
        -------
        model: torch.nn.Module
            A converted pytorch model.
        """
        super().__init__()
        self.onnx_model = onnx_model
        self.batch_dim = batch_dim
        self.experimental = experimental
        self.debug = debug
        self.enable_pruning = enable_pruning

        self.input_names = get_inputs_names(onnx_model.graph)
        self.output_names = get_outputs_names(onnx_model.graph)
        custom_ops = normalize_custom_ops(custom_ops)
        opset_version = get_opset_version(
            onnx_model, known_domains={domain for domain, _ in custom_ops}
        )

        # Create mapping from node (identified by first output) to submodule
        self.mapping = {}
        for op_id, op_name, op in convert_operations(
            onnx_model.graph,
            opset_version,
            batch_dim,
            enable_pruning,
            custom_ops,
        ):
            setattr(self, op_name, op)
            if isinstance(op, Loop) and debug:
                raise NotImplementedError("debug-mode with Loop node not implemented.")
            self.mapping[op_id] = op_name

        # Store initializers as buffers
        for tensor in self.onnx_model.graph.initializer:
            buffer_name = get_buffer_name(tensor.name)
            array = numpy_helper.to_array(tensor)
            if array.dtype.kind in ("O", "S", "U"):
                # String tensors have no torch counterpart, keep them as numpy arrays
                setattr(self, buffer_name, array)
            else:
                self.register_buffer(buffer_name, torch.tensor(array))

        # Compute activation dependencies, mapping each node to its dependents
        self.needed_by = compute_activation_dependencies(
            self.onnx_model.graph, self, self.mapping
        )

    def forward(self, *input_list, **input_dict):
        if len(input_list) > 0 and len(input_dict) > 0:
            raise ValueError(
                "forward-pass accepts either input_list (positional args) or "
                "input_dict (keyword args) but not both"
            )
        inputs = input_list
        if len(input_dict) > 0:
            inputs = [input_dict[key] for key in self.input_names]

        activations = dict(zip(self.input_names, inputs))
        # Inputs are freed once consumed, debug mode needs them for every node
        debug_inputs = list(inputs) if self.debug else None
        still_needed_by = deepcopy(self.needed_by)

        for node in self.onnx_model.graph.node:
            # Identifying the layer ids and names
            out_op_id = node.output[0]
            out_op_name = self.mapping[out_op_id]
            in_op_names = [
                self.mapping.get(in_op_id, in_op_id)
                for in_op_id in node.input
                if in_op_id in activations
            ]

            # getting correct layer
            op = getattr(self, out_op_name)

            # if first layer choose input as in_activations
            # if not in_op_names and len(node.input) == 1:
            #    in_activations = input
            if isinstance(op, STANDARD_LAYERS) or (
                isinstance(op, COMPOSITE_LAYERS)
                and any(isinstance(x, STANDARD_LAYERS) for x in op.modules())
            ):
                in_activations = [
                    activations[in_op_id]
                    for in_op_id in node.input
                    if in_op_id in activations
                ]
            else:
                in_activations = [
                    (
                        OMITTED_INPUT
                        if in_op_id == ""
                        else (
                            activations[in_op_id]
                            if in_op_id in activations
                            # if in_op_id not in activations neither in parameters
                            # then it must be the initial input
                            else get_init_parameter([self], in_op_id)
                        )
                    )
                    for in_op_id in node.input
                ]

            in_activations = [in_act for in_act in in_activations if in_act is not None]
            in_activations = resolve_omitted_inputs(in_activations)

            # store activations for next layer
            if isinstance(op, (Loop, SubgraphOperator)):
                outputs = op((self,), activations, *in_activations)
                for out_op_id, output in zip(node.output, outputs):
                    activations[out_op_id] = output
            elif isinstance(op, partial) and op.func == torch.cat:
                activations[out_op_id] = op(in_activations)
            elif isinstance(op, Identity):
                # After batch norm fusion the batch norm parameters
                # were all passed to identity instead of first one only
                activations[out_op_id] = op(in_activations[0])
            elif isinstance(op, MULTIOUTPUT_LAYERS) or (
                isinstance(op, COMPOSITE_LAYERS)
                and any(isinstance(x, MULTIOUTPUT_LAYERS) for x in op.modules())
            ):
                for out_op_id, output in zip(node.output, op(*in_activations)):
                    activations[out_op_id] = output
            else:
                activations[out_op_id] = op(*in_activations)

            # Remove activations that are no longer needed
            for in_op_id in node.input:
                if in_op_id in still_needed_by:
                    still_needed_by[in_op_id].discard(out_op_id)
                    if len(still_needed_by[in_op_id]) == 0:
                        # A graph output outlives its last consumer
                        if (
                            in_op_id in activations
                            and in_op_id not in self.output_names
                        ):
                            del activations[in_op_id]

            if self.debug:
                # compare if the activations of pytorch are the same as from onnxruntime
                debug_model_conversion(
                    self.onnx_model,
                    debug_inputs,
                    [activations[out_op_id] for out_op_id in node.output],
                    node,
                )

        # collect all outputs
        outputs = [activations[x] for x in self.output_names]
        if len(outputs) == 1:
            outputs = outputs[0]
        return outputs
