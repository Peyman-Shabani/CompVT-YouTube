import sys
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.manual_seed(seed)

# ---- data: only 500 training digits
def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    return d.data.float().view(-1, 784) / 255, d.targets

X, y = load(train=True)
order = torch.randperm(60000)
X_train, y_train = X[order[:500]], y[order[:500]]
X_val, y_val = X[order[500:5500]], y[order[500:5500]]
X_test, y_test = load(train=False)

# ---- train a small network
LR, STEPS = 0.1, 4000

def train(l2=0.0, l1=0.0, watch=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    weights = [net[0].weight, net[2].weight]
    biases = [net[0].bias, net[2].bias]
    opt = torch.optim.SGD([
        {"params": weights, "weight_decay": 2 * l2},   # = l2 * (w**2).sum()
        {"params": biases, "weight_decay": 0.0},       # no penalty
    ], lr=LR)
    for step in range(STEPS + 1):
        if watch and step % 100 == 0:
            watch(step, net)
        i = torch.randint(0, 500, (50,))
        loss = nn.functional.cross_entropy(net(X_train[i]), y_train[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if l1 > 0:                         # L1 on the pixels: soft threshold
            with torch.no_grad():
                w = net[0].weight
                w.copy_(torch.sign(w) * torch.clamp(w.abs() - LR * l1, min=0))
    return net

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(dim=1) == y).float().mean().item()

# ---- choose lambda on the validation digits
def best(name, lams):
    scores = [accuracy(train(**{name: lam}), X_val, y_val) for lam in lams]
    return lams[scores.index(max(scores))]

best_l2 = best("l2", [1e-3, 3e-3, 1e-2, 2e-2])
best_l1 = best("l1", [1e-4, 3e-4, 1e-3, 2e-3])
print(f"best lambda:   L2 {best_l2}   L1 {best_l1}")
models = {"no penalty": {}, "L2": {"l2": best_l2}, "L1": {"l1": best_l1}}

# ---- live: the window (how strongly the network uses each pixel)
fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
history = {}
for ax, (name, penalty) in zip(axes, models.items()):
    image = ax.imshow(torch.zeros(28, 28), cmap="magma", vmin=0)
    ax.set(xticks=[], yticks=[])
    history[name] = []

    def watch(step, net):
        use = net[0].weight.detach().norm(dim=0)       # one number per pixel
        history[name].append(use)
        image.set_data(use.view(28, 28))
        image.set_clim(0, use.max())
        ax.set_title(f"{name}   step {step:,}\n"
                     f"pixels used: {(use > 0).sum()} of 784")
        refresh(fig)

    net = train(**penalty, watch=watch)
    print(f"{name:12s} train {accuracy(net, X_train, y_train):.3f}"
          f"   test {accuracy(net, X_test, y_test):.4f}"
          f"   pixels used {(history[name][-1] > 0).sum()}")

torch.save(history, HERE / f"digits_history_seed{seed}.pt")
fig.savefig(HERE / f"digits_seed{seed}.png", dpi=110)
plt.show()             # keep the window open until it is closed
