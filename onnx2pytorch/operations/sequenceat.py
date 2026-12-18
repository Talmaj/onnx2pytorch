import torch
from torch import nn


class SequenceAt(nn.Module):
    def forward(self, input_sequence, position: torch.Tensor):
        # Sequences are lists of tensors. Indexing anything else, such as a
        # string tensor, would hand a raw Python object to the next operator.
        if not isinstance(input_sequence, (list, tuple)):
            raise TypeError(
                "SequenceAt expects a sequence, got {}.".format(
                    type(input_sequence).__name__
                )
            )
        return input_sequence[int(position)]
