import torch
x = torch.randn(1_000, 1_000, device="cuda")
y = x @ x.t()
print(y.mean().item())