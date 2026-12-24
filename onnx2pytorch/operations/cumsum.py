import torch
from torch import nn

from onnx2pytorch.utils import as_input_dtype


class CumSum(nn.Module):
    def __init__(self, exclusive=0, reverse=0):
        self.exclusive = bool(exclusive)
        self.reverse = bool(reverse)
        super().__init__()

    def forward(self, x: torch.Tensor, axis: torch.Tensor):
        dim = int(axis)
        if self.reverse:
            x = torch.flip(x, [dim])
        if self.exclusive:
            # Slices stay empty on a zero-length axis without a shape-dependent branch.
            x = x.transpose(dim, -1)
            zeros = torch.zeros_like(x[..., :1])
            x = torch.cat((zeros, x[..., :-1]), dim=-1).transpose(dim, -1)
        y = as_input_dtype(torch.cumsum(x, dim=dim), x)
        if self.reverse:
            y = torch.flip(y, [dim])
        return y
