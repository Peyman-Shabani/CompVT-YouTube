from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from compare import load
from resnet import network
from live_style import *

HERE = Path(__file__).parent

# ---- how strong is the learning signal in every layer?
def strength(shortcut, runs=5):
    total = 0
    for seed in range(runs):
        torch.manual_seed(seed)
        net = network(9, shortcut)
        i = torch.randint(0, len(X), (64,))
        F.cross_entropy(net(X[i]), y[i]).backward()
        total = total + torch.tensor([
            m.weight.grad.norm() / m.weight.norm()
            for m in net.modules() if isinstance(m, nn.Conv2d)])
    return total / runs

if __name__ == "__main__":
    X, y = load(True)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for name, shortcut, color in (("plain", False, LAVENDER),
                                  ("with shortcuts", True, YELLOW)):
        s = strength(shortcut)
        print(f"{name:15} first layer {s[0]:.4f}   last layer {s[-1]:.4f}")
        ax.plot(range(1, len(s) + 1), s, "o-", color=color, lw=2, label=name)
    ax.set(xlabel="layer", ylabel="strength of the signal", yscale="log")
    ax.legend()
    fig.savefig(HERE / "message.png", dpi=110)
    plt.show()         # keep the window open until it is closed
