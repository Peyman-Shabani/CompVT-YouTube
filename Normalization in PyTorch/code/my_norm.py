from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- layer normalization: one example at a time (a row)
class MyLayerNorm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n))
        self.shift = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, correction=0)
        x = (x - mean) / torch.sqrt(var + 1e-5)
        return x * self.scale + self.shift

# ---- batch normalization: one neuron at a time (a column)
class MyBatchNorm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n))
        self.shift = nn.Parameter(torch.zeros(n))
        self.register_buffer("run_mean", torch.zeros(n))
        self.register_buffer("run_var", torch.ones(n))

    def forward(self, x):
        if self.training:                       # use this batch
            mean = x.mean(dim=0)
            var = x.var(dim=0, correction=0)
            with torch.no_grad():               # and remember it
                self.run_mean += 0.1 * (mean - self.run_mean)
                self.run_var += 0.1 * (x.var(dim=0) - self.run_var)
        else:                                   # use the memory
            mean, var = self.run_mean, self.run_var
        x = (x - mean) / torch.sqrt(var + 1e-5)
        return x * self.scale + self.shift

# ---- a small table: 4 examples (rows), 4 neurons (columns)
x = torch.tensor([[2., 8., 8., 2.],
                  [6., 1., 3., 2.],
                  [6., 4., 9., 5.],
                  [2., 3., 0., 7.]])
torch.set_printoptions(precision=1, sci_mode=False)
print("batch norm, first column:", MyBatchNorm(4)(x)[:, 0].detach())
print("layer norm, first row:   ", MyLayerNorm(4)(x)[0].detach())

# ---- compare with PyTorch: 100 batches in training, then in use
pairs = {"batch": (MyBatchNorm(50), nn.BatchNorm1d(50)),
         "layer": (MyLayerNorm(50), nn.LayerNorm(50))}
for name, (mine, torchs) in pairs.items():
    for _ in range(100):
        x = 3 * torch.randn(64, 50) + 5
        gap = (mine(x) - torchs(x)).abs().max().item()
    mine.eval(), torchs.eval()
    gap_use = (mine(x) - torchs(x)).abs().max().item()
    print(f"{name} norm, largest difference:"
          f"   training {gap:.6f}   in use {gap_use:.6f}")

# ---- live: what each one does to a batch
fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
images = [ax.imshow(torch.zeros(16, 16), cmap=W_MAP, vmin=-v, vmax=v)
          for ax, v in zip(axes, [12, 2.5, 2.5])]
for ax, name in zip(axes, ["before", "batch norm", "layer norm"]):
    ax.set(title=name, xticks=[], yticks=[],
           xlabel="neurons", ylabel="examples")

columns = 4 * torch.randn(1, 16)                # some neurons are always high
rows = 4 * torch.randn(16, 1)                   # some examples too
for step in range(60):
    x = columns + rows + torch.randn(16, 16)
    outs = [x, MyBatchNorm(16)(x), MyLayerNorm(16)(x)]
    for image, out in zip(images, outs):
        image.set_data(out.detach())
    fig.suptitle(f"batch {step + 1}")
    refresh(fig, 0.1)

fig.savefig(HERE / "my_norm.png", dpi=110)
plt.show()             # keep the window open until it is closed
