import torch
from torch import nn

from onnx2pytorch.utils import check_sequence


class SequenceInsert(nn.Module):
    def forward(
        self,
        input_sequence,
        tensor: torch.Tensor,
        position: torch.Tensor = None,
    ):
        output_sequence = list(check_sequence(input_sequence, "SequenceInsert"))
        if position is None:
            output_sequence.append(tensor)
            return output_sequence
        index = int(position)
        if index < 0:
            index += len(output_sequence)
        output_sequence.insert(index, tensor)
        return output_sequence
