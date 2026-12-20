from torch import nn


class CustomOperator(nn.Module):
    """
    Wraps an operator built by a user supplied ``custom_ops`` factory.

    The wrapped operator receives the node's inputs positionally, in ONNX order.
    It returns one value per output the node names: a single value when the node
    names one output, a sequence otherwise. Optional outputs the node leaves out
    (empty names) get no value. The wrapper always returns a tuple aligned with
    the node's outputs, with None for the omitted ones, so the converted model
    can treat every custom operator as multi-output.
    """

    def __init__(self, op, output_names):
        super().__init__()
        if not callable(op):
            raise TypeError(
                "custom_ops factory must return a callable, got {}.".format(
                    type(op).__name__
                )
            )
        self.op = op
        self.present = tuple(bool(name) for name in output_names)
        self.num_outputs = sum(self.present)

    def forward(self, *inputs):
        outputs = self.op(*inputs)
        if self.num_outputs == 0:
            outputs = ()
        elif self.num_outputs == 1:
            outputs = (outputs,)
        else:
            outputs = tuple(outputs)
            if len(outputs) != self.num_outputs:
                raise ValueError(
                    "Custom operator returned {} outputs, the node has {}.".format(
                        len(outputs), self.num_outputs
                    )
                )
        values = iter(outputs)
        return tuple(next(values) if present else None for present in self.present)

    def extra_repr(self) -> str:
        if isinstance(self.op, nn.Module):
            return ""
        return "op={!r}".format(self.op)
