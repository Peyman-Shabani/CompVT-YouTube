import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from live_style import *
from gnn import mean_matrix, GNN, load_cora

HERE = Path(__file__).parent
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- the same data and the same 140 labelled papers as cora_papers.py
words, topic, links, names = load_cora(HERE / "data")
n = len(topic)
x = words / words.sum(dim=1, keepdim=True)
P = mean_matrix(links, n)

g = torch.Generator().manual_seed(seed)
order = torch.randperm(n, generator=g)
train = torch.cat([order[topic[order] == c][:20] for c in range(7)])
test = order[~torch.isin(order, train)]
x, topic, P = x.to(device), topic.to(device), P.to(device)

# ---- live: one bar per number of layers
depths = [1, 2, 3, 4, 6, 8]
fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
bars = ax.bar([str(k) for k in depths], [0] * 6, color=LAVENDER)
ax.set(ylim=(0, 1), xlabel="number of layers",
       title="topic right, on unlabelled papers")
ax.axhline(1 / 7, color=GREY, lw=1, ls="--")    # guessing

for bar, k in zip(bars, depths):
    torch.manual_seed(seed)
    net = GNN([1433] + [16] * (k - 1) + [7], dropout=0.5).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
    for step in range(201):
        net.train()
        loss = F.cross_entropy(net(x, P)[train], topic[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(x, P).argmax(dim=1)
    right = (pred == topic)[test].float().mean().item()
    bar.set_height(right)
    mid = bar.get_x() + bar.get_width() / 2
    ax.text(mid, right + 0.02, f"{right:.0%}", ha="center", color=WHITE)
    refresh(fig)
    print(f"{k} layers   topic right: {right:.1%}"
          f"   training loss {loss.item():.2f}")

max(bars, key=lambda b: b.get_height()).set_color(YELLOW)   # the best
refresh(fig)
fig.savefig(HERE / f"layers_seed{seed}.png", dpi=110)
plt.show()
