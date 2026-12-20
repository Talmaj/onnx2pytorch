import torch
from torch import nn

from onnx2pytorch.utils import check_sequence


class SequenceAt(nn.Module):
    def forward(self, input_sequence, position: torch.Tensor):
        check_sequence(input_sequence, "SequenceAt")
        return input_sequence[int(position)]
