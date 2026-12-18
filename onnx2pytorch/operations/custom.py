from torch import nn


class CustomOperator(nn.Module):
    """
    Wraps an operator built by a user supplied ``custom_ops`` factory.

    The wrapped operator receives the node's inputs positionally, in ONNX order.
    It returns a single value for a node with one output, or a sequence with one
    value per output for a node with several outputs. The wrapper always returns
    a tuple, so the converted model can treat every custom operator as
    multi-output.
    """

    def __init__(self, op, num_outputs):
        super().__init__()
        if not callable(op):
            raise TypeError(
                "custom_ops factory must return a callable, got {}.".format(
                    type(op).__name__
                )
            )
        self.op = op
        self.num_outputs = num_outputs

    def forward(self, *inputs):
        outputs = self.op(*inputs)
        if self.num_outputs == 1:
            return (outputs,)
        outputs = tuple(outputs)
        if len(outputs) != self.num_outputs:
            raise ValueError(
                "Custom operator returned {} outputs, the node has {}.".format(
                    len(outputs), self.num_outputs
                )
            )
        return outputs

    def extra_repr(self) -> str:
        if isinstance(self.op, nn.Module):
            return ""
        return "op={!r}".format(self.op)
