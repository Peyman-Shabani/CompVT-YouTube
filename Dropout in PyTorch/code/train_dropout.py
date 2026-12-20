from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---- data: only 1,000 training digits
def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    X = d.data.float().view(-1, 784) / 255
    return X.to(device), d.targets.to(device)

X, y = load(train=True)
order = torch.randperm(60000)
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_val, y_val = X[order[1000:11000]], y[order[1000:11000]]
X_test, y_test = load(train=False)

# ---- the network: dropout after each hidden layer
def new_network(p):
    return nn.Sequential(
        nn.Linear(784, 1024), nn.ReLU(), nn.Dropout(p),
        nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(p),
        nn.Linear(1024, 10)).to(device)

def train_one_pass(net, opt):
    net.train()                                 # dropout on
    for i in torch.randperm(1000, device=device).split(50):
        loss = nn.functional.cross_entropy(net(X_train[i]), y_train[i])
        opt.zero_grad()
        loss.backward()
        opt.step()

@torch.no_grad()
def mistakes(net, X, y):
    net.eval()                                  # dropout off
    return (net(X).argmax(dim=1) != y).sum().item()

# ---- two networks: without and with dropout
RATES, PASSES = [0.0, 0.5], 200
nets = {p: new_network(p) for p in RATES}
opts = {p: torch.optim.Adam(nets[p].parameters(), lr=0.001) for p in RATES}
history = {p: [] for p in RATES}

# ---- live: mistakes on the validation digits
fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
lines = {p: ax.plot([], [], color=c, lw=2, label=f"dropout rate {p}")[0]
         for p, c in zip(RATES, [LAVENDER, YELLOW])}
ax.set(xlim=(0, PASSES), ylim=(600, 1400),
       xlabel="passes over the training digits",
       ylabel="mistakes on 10,000 validation digits")
ax.legend()

for k in range(1, PASSES + 1):
    for p in RATES:
        train_one_pass(nets[p], opts[p])
        history[p].append(mistakes(nets[p], X_val, y_val))
        lines[p].set_data(range(1, k + 1), history[p])
    ax.set_title(f"pass {k}")
    refresh(fig)

for p in RATES:
    train_m = mistakes(nets[p], X_train, y_train)
    test_m = mistakes(nets[p], X_test, y_test)
    print(f"rate {p} mistakes:  training {train_m} of 1,000"
          f"   test {test_m} of 10,000")

torch.save(nets[0.5].state_dict(), HERE / "dropout_net.pt")
torch.save(history, HERE / "train_history.pt")
fig.savefig(HERE / "train_dropout.png", dpi=110)
plt.show()             # keep the window open until it is closed
