from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from diffusion import practice, create, STEPS
from live_style import *

HERE = Path(__file__).parent

def spiral(n):                                  # 2,000 points on a spiral
    a = 3 * torch.pi * (0.25 + 0.75 * torch.rand(n).sqrt())
    p = torch.stack([a * a.cos(), a * a.sin()], dim=1) / 6
    return p + 0.03 * torch.randn(n, 2)

# ---- a small network: where is the point, and which step is it?
class Network(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.step = nn.Embedding(STEPS, width)
        self.place = nn.Linear(2, width)
        self.net = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t):
        return self.net(self.place(x) + self.step(t))

if __name__ == "__main__":
    torch.manual_seed(0)
    X = spiral(2000)
    net = Network()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    for step in range(8001):
        x = X[torch.randint(0, len(X), (512,))]
        loss = practice(net, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"step {step:5}   error {loss.item():.3f}")

    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    def show(x, t):
        if t % 4 == 0:
            ax.clear()
            ax.scatter(*x.T, s=6, color=YELLOW)
            ax.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), title=f"step {t}")
            refresh(fig)
    create(net, (2000, 2), show=show)
    fig.savefig(HERE / "points.png", dpi=110)
    plt.show()         # keep the window open until it is closed
