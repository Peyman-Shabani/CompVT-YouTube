import sys
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000    # training digits
RATES, N_SETS, STEPS = [0.0, 0.2, 0.5, 0.8, 0.95], 5, 10_000

def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    X = d.data.float().view(-1, 784) / 255
    return X.to(device), d.targets.to(device)

X, y = load(train=True)
X_test, y_test = load(train=False)

def train(p, X, y):
    net = nn.Sequential(
        nn.Linear(784, 1024), nn.ReLU(), nn.Dropout(p),
        nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(p),
        nn.Linear(1024, 10)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for step in range(STEPS):
        i = torch.randint(0, len(X), (50,), device=device)
        loss = nn.functional.cross_entropy(net(X[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()                           # dropout off

@torch.no_grad()
def mistakes(net, X, y):
    return (net(X).argmax(dim=1) != y).sum().item()

# ---- live: one dot for each training set, a bar for the average
fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
bars = ax.bar([str(p) for p in RATES], [0] * len(RATES), color=LAVENDER)
ax.set(xlabel="dropout rate", ylabel="mistakes on 10,000 test digits",
       title=f"{N:,} training digits")

val, test = torch.zeros(N_SETS, len(RATES)), torch.zeros(N_SETS, len(RATES))
for s in range(N_SETS):
    torch.manual_seed(s)
    order = torch.randperm(60000)               # a new training set
    tr, va = order[:N], order[50000:]
    for k, p in enumerate(RATES):
        net = train(p, X[tr], y[tr])
        val[s, k] = mistakes(net, X[va], y[va])
        test[s, k] = mistakes(net, X_test, y_test)
        bars[k].set_height(test[:s + 1, k].mean())
        ax.plot(k, test[s, k], "o", color=WHITE)
        ax.set_ylim(0, 1.1 * test.max())
        refresh(fig)
    print(f"set {s + 1}:", test[s].int().tolist(), flush=True)

print("rate       ", RATES)
print("validation ", val.mean(dim=0).round().int().tolist())
print("test       ", test.mean(dim=0).round().int().tolist())
torch.save({"val": val, "test": test}, HERE / f"compare_{N}.pt")
fig.savefig(HERE / f"compare_{N}.png", dpi=110)
plt.show()             # keep the window open until it is closed
