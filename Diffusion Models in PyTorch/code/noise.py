from pathlib import Path
import torch
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
STEPS = 200

# ---- how much of the picture is left after t steps
beta = torch.linspace(1e-4, 0.05, STEPS)        # the noise of each step
left = torch.cumprod(1 - beta, dim=0)           # 1 = all, 0 = nothing

def add_noise(x, t, noise):                     # jump straight to step t
    a = left.to(x.device)[t].view(-1, *[1] * (x.dim() - 1))
    return a.sqrt() * x + (1 - a).sqrt() * noise

def load(device="cpu"):
    d = MNIST(HERE / "data", train=True, download=True)
    x = d.data.float().to(device) / 127.5 - 1       # from -1 to 1
    return x[:, None], d.targets.to(device)

if __name__ == "__main__":
    torch.manual_seed(0)
    X, _ = load()
    x, noise = X[7:8], torch.randn(1, 1, 28, 28)
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    for t in range(0, STEPS, 4):
        ax.clear()
        ax.imshow(add_noise(x, torch.tensor([t]), noise)[0, 0], cmap="gray",
                  vmin=-1, vmax=1)
        ax.set(title=f"step {t}", xticks=[], yticks=[])
        refresh(fig)
    print(f"left of the picture after {STEPS} steps: {left[-1]:.3f}")
    plt.show()         # keep the window open until it is closed
