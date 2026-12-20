from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- the trained network (run train_dropout.py first) and the test digits
net = nn.Sequential(
    nn.Linear(784, 1024), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(1024, 10))
net.load_state_dict(torch.load(HERE / "dropout_net.pt", map_location="cpu"))
d = MNIST(root=HERE / "data", train=False, download=True)
X, y = d.data.float().view(-1, 784) / 255, d.targets

@torch.no_grad()
def mistakes():
    return (net(X).argmax(dim=1) != y).sum().item()

# ---- the bug: testing without net.eval()
net.train()
print("forgot eval():", [mistakes() for _ in range(5)])
net.eval()
print("with eval():  ", [mistakes() for _ in range(5)])

# ---- the same effect, on purpose: 100 answers for each digit
net.train()
with torch.no_grad():
    answers = torch.stack([net(X).argmax(dim=1) for _ in range(100)])
votes = nn.functional.one_hot(answers, 10).sum(dim=0)   # 10,000 x 10
agree, winner = votes.max(dim=1)
wrong = winner != y

groups = {"all 100 agree": agree == 100,
          "90 to 99 agree": (agree >= 90) & (agree < 100),
          "under 90 agree": agree < 90}
for name, group in groups.items():
    percent = 100 * wrong[group].float().mean()
    print(f"{name:15s} {group.sum():5d} digits   wrong: {percent:.1f}%")

# ---- live: a clear digit and an unclear one, one answer at a time
clear, unclear = agree.argmax().item(), agree.argmin().item()
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained",
                         width_ratios=[1, 2])
bars = []
for (ax, ax_v), i in zip(axes, [clear, unclear]):
    ax.imshow(X[i].view(28, 28), cmap="gray")
    ax.set(xticks=[], yticks=[], title=f"true label: {y[i]}")
    bars.append(ax_v.bar(range(10), [0] * 10, color=YELLOW))
    ax_v.set(xticks=range(10), ylim=(0, 100), ylabel="answers")

for n in range(1, 101):
    for row, i in zip(bars, [clear, unclear]):
        count = torch.bincount(answers[:n, i], minlength=10)
        for bar, c in zip(row, count.tolist()):
            bar.set_height(c)
    fig.suptitle(f"{n} answers with dropout on")
    refresh(fig, 0.03)

fig.savefig(HERE / "eval_bug.png", dpi=110)
plt.show()             # keep the window open until it is closed
