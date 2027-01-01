"""CUDA-only smoke checks (skipped automatically on CPU-only machines)."""

import pytest
import torch

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
]


def test_cuda_bf16_matmul_backward_step():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    layer = torch.nn.Linear(8, 8).to(device)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    inputs = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = layer(inputs).float().pow(2).mean()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in layer.parameters()
    )
    optimizer.step()
    assert torch.isfinite(layer.weight).all()
