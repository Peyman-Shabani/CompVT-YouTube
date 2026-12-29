from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
import matplotlib.pyplot as plt
from resnet import network
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH = 10, 128

# ---- small color photos of 10 things: planes, cars, birds, cats ...
def load(train):
    d = CIFAR10(HERE / "data", train=train, download=True)
    x = torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.49, 0.48, 0.45]).view(1, 3, 1, 1)
    return ((x - mean) / 0.25).to(device), torch.tensor(d.targets).to(device)

def change(x):                          # flip and move the photos a little
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    a, b = torch.randint(0, 9, (2,)).tolist()
    return F.pad(x, (4, 4, 4, 4))[:, :, a:a + 32, b:b + 32]

@torch.no_grad()
def wrong(net, X, y):
    net.eval()
    right = sum((net(X[i:i + 500]).argmax(1) == y[i:i + 500]).sum().item()
                for i in range(0, len(X), 500))
    net.train()
    return 100 - 100 * right / len(X)

if __name__ == "__main__":
    X, y = load(True)
    X_new, y_new = load(False)
    names = {(3, False): ("plain, 20 layers", LAVENDER, "--"),
             (9, False): ("plain, 56 layers", LAVENDER, "-"),
             (3, True): ("shortcuts, 20 layers", YELLOW, "--"),
             (9, True): ("shortcuts, 56 layers", YELLOW, "-")}
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for (n, shortcut), (name, color, style) in names.items():
        torch.manual_seed(0)
        net = network(n, shortcut).to(device)
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9,
                              weight_decay=1e-4)
        steps = EPOCHS * (len(X) // BATCH)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, steps)
        line, = ax.plot([], [], style, color=color, lw=3, label=name)
        ax.set(xlim=(0, EPOCHS), ylim=(0, 90), xlabel="epoch",
               ylabel="% wrong on the photos it learns from")
        ax.legend()
        history = []
        for epoch in range(EPOCHS):
            order = torch.randperm(len(X), device=device)
            for k in range(len(X) // BATCH):
                i = order[k * BATCH:(k + 1) * BATCH]
                loss = F.cross_entropy(net(change(X[i])), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                plan.step()
            history.append(wrong(net, X[:10000], y[:10000]))
            line.set_data(range(1, len(history) + 1), history)
            refresh(fig)
        print(f"{name:21} known {history[-1]:4.1f}% wrong   "
              f"new {wrong(net, X_new, y_new):4.1f}% wrong")
    fig.savefig(HERE / "compare.png", dpi=110)
    plt.show()         # keep the window open until it is closed
