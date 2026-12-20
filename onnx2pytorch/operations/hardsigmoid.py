import torch
from torch import nn


def _equal_as_float32(value, target):
    """
    Compare two scalars after rounding both to float32.

    ONNX stores float attributes as float32, but they reach us as Python
    floats (float64), so 1/6 arrives as 0.1666666716337204 rather than
    0.16666666666666666. Rounding both sides to float32 matches every
    spelling of the same float32 value and nothing else.
    """
    return bool(
        torch.as_tensor(value, dtype=torch.float32)
        == torch.as_tensor(target, dtype=torch.float32)
    )


class Hardsigmoid(nn.Module):
    def __new__(cls, alpha=0.2, beta=0.5):
        """
        If alpha and beta same as default values for torch's Hardsigmoid,
        return torch's Hardsigmoid. Else, return custom Hardsigmoid.
        """
        if _equal_as_float32(alpha, 1 / 6) and _equal_as_float32(beta, 0.5):
            return nn.Hardsigmoid()
        else:
            return super().__new__(cls)

    def __init__(self, alpha=0.2, beta=0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input):
        return torch.clip(input * self.alpha + self.beta, 0, 1)
