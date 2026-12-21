import torch
import pytest

from onnx2pytorch.operations.range import Range


@pytest.mark.parametrize(
    "start, limit, delta, expected",
    [
        (3, 9, 3, torch.tensor([3, 6])),
        (10, 4, -2, torch.tensor([10, 8, 6])),
        (10, 6, -3, torch.tensor([10, 7])),
        (3, 1, 1, torch.empty(0, dtype=torch.int64)),
        (1, 3, -1, torch.empty(0, dtype=torch.int64)),
        (1, 1, 1, torch.empty(0, dtype=torch.int64)),
    ],
)
def test_range(start, limit, delta, expected):
    op = Range()
    torch.testing.assert_close(op(start, limit, delta), expected)


def test_range_zero_step():
    with pytest.raises(RuntimeError, match="step"):
        Range()(torch.tensor(1), torch.tensor(3), torch.tensor(0))
