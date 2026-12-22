from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data: 50,000 digits for training, 10,000 for validation
def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    X = d.data.float().view(-1, 784) / 255
    return X.to(device), d.targets.to(device)

X, y = load(train=True)
X_val, y_val = X[50000:], y[50000:]
X_test, y_test = load(train=False)

# ---- the network: 10 hidden layers, normalization in each one
def new_network(norm):
    parts, n = [], 784
    for _ in range(10):
        parts += [nn.Linear(n, 100), norm(100), nn.ReLU()]
        n = 100
    return nn.Sequential(*parts, nn.Linear(100, 10)).to(device)

def train_step(net, opt, batch):
    net.train()
    i = torch.randint(0, 50000, (batch,), device=device)
    loss = nn.functional.cross_entropy(net(X[i]), y[i])
    opt.zero_grad()
    loss.backward()
    opt.step()

@torch.no_grad()
def mistakes(net, X, y):
    net.eval()
    return (net(X).argmax(dim=1) != y).sum().item()

NORMS = {"none": lambda n: nn.Identity(),
         "batch": nn.BatchNorm1d, "layer": nn.LayerNorm}

if __name__ == "__main__":
    STEPS, BATCH = 3000, 64
    nets, opts = {}, {}
    for name, norm in NORMS.items():
        torch.manual_seed(0)                    # the same starting weights
        nets[name] = new_network(norm)
        opts[name] = torch.optim.SGD(nets[name].parameters(), lr=0.01)

    # ---- live: mistakes on the validation digits
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    lines = {k: ax.plot([], [], color=c, lw=2, label=k)[0]
             for k, c in zip(NORMS, [WHITE, YELLOW, LAVENDER])}
    ax.set(xlim=(0, STEPS), ylim=(0, 10000), xlabel="training step",
           ylabel="mistakes on 10,000 validation digits")
    ax.legend()
    history = {name: [] for name in NORMS}
    steps = []

    for step in range(STEPS + 1):
        if step % 50 == 0:
            steps.append(step)
            for name, net in nets.items():
                history[name].append(mistakes(net, X_val, y_val))
                lines[name].set_data(steps, history[name])
            ax.set_title(f"step {step}")
            refresh(fig)
        for name in NORMS:
            train_step(nets[name], opts[name], BATCH)

    for name, net in nets.items():
        print(f"{name:6s} {mistakes(net, X_test, y_test)}"
              f" mistakes on 10,000 test digits")
        torch.save(net.state_dict(), HERE / f"{name}_net.pt")
    torch.save((steps, history), HERE / "train_history.pt")
    fig.savefig(HERE / "train_norm.png", dpi=110)
    plt.show()         # keep the window open until it is closed
