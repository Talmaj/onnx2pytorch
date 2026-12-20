import torch
from torch import nn

from onnx2pytorch.utils import check_sequence


class SequenceErase(nn.Module):
    def forward(self, input_sequence, position: torch.Tensor = None):
        output_sequence = list(check_sequence(input_sequence, "SequenceErase"))
        index = -1 if position is None else int(position)
        del output_sequence[index]
        return output_sequence
