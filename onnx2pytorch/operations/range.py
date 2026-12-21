import torch
from torch import nn


class Range(nn.Module):
    def forward(self, start: torch.Tensor, limit: torch.Tensor, delta: torch.Tensor):
        # ONNX returns an empty vector when the step points away from the limit.
        # Compare the bounds directly so even the int64 endpoints are safe.
        empty = ((start > limit) & (delta > 0)) | ((start < limit) & (delta < 0))
        if isinstance(start, torch.Tensor):
            end = torch.where(empty, start, limit)
            return torch.arange(
                start, end, delta, dtype=start.dtype, device=start.device
            )

        return torch.arange(start, start if empty else limit, delta)
