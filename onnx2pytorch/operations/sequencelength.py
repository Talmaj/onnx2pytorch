import torch
from torch import nn

from onnx2pytorch.utils import check_sequence


class SequenceLength(nn.Module):
    def forward(self, input_sequence):
        check_sequence(input_sequence, "SequenceLength")
        return torch.tensor(len(input_sequence), dtype=torch.int64)
