from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent

# ---- 1,000 digits
d = MNIST(root=HERE / "data", train=True, download=True)
X = d.data[:1000].float().view(-1, 784) / 255

# ---- a deep network: 10 hidden layers, 100 neurons each, not trained yet
def layers(norm):
    sizes = [784] + [100] * 10
    return [nn.Sequential(nn.Linear(a, b), norm(b), nn.ReLU())
            for a, b in zip(sizes, sizes[1:])]

NORMS = {"no normalization": (lambda n: nn.Identity(), WHITE),
         "batch norm": (nn.BatchNorm1d, YELLOW),
         "layer norm": (nn.LayerNorm, LAVENDER)}

# ---- live: how different are the digits, after each layer?
fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
ax.set(xlim=(0.5, 10.5), ylim=(1e-5, 2), yscale="log", xlabel="hidden layer",
       ylabel="difference between the digits")

for name, (norm, color) in NORMS.items():
    torch.manual_seed(0)                        # the same starting weights
    x, spread = X, []
    line = ax.plot([], [], "o-", color=color, lw=2, label=name)[0]
    ax.legend(loc="lower left")
    for layer in layers(norm):
        with torch.no_grad():
            x = layer(x)
        spread.append(x.std(dim=0).mean().item())
        line.set_data(range(1, len(spread) + 1), spread)
        refresh(fig, 0.2)
    print(f"{name:17s}", " ".join(f"{s:.5f}" for s in spread))

fig.savefig(HERE / "fading.png", dpi=110)
plt.show()             # keep the window open until it is closed
