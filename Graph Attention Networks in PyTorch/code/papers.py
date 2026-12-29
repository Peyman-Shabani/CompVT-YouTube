import sys
import tarfile
import urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from gat import Network
from live_style import *

HERE = Path(__file__).parent
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Cora: 2,708 papers, the words in each, and who cites whom
URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"

def load_cora(folder):
    if not (folder / "cora" / "cora.content").exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, folder / "cora.tgz")
        with tarfile.open(folder / "cora.tgz") as f:
            f.extractall(folder, filter="data")
    rows = [r.split("\t") for r in open(folder / "cora" / "cora.content")]
    number = {r[0]: k for k, r in enumerate(rows)}
    topics = sorted({r[-1].strip() for r in rows})
    words = torch.tensor([[float(v) for v in r[1:-1]] for r in rows])
    topic = torch.tensor([topics.index(r[-1].strip()) for r in rows])
    A = torch.eye(len(rows))                    # every paper sees itself
    for line in open(folder / "cora" / "cora.cites"):
        i, j = (number[name] for name in line.split())
        A[i, j] = A[j, i] = 1
    return words / words.sum(dim=1, keepdim=True), topic, A

x, topic, A = load_cora(HERE / "data")

# ---- only 20 papers per topic have a label: 140 in total
torch.manual_seed(seed)
order = torch.randperm(len(topic))
train = torch.cat([order[topic[order] == c][:20] for c in range(7)])
test = order[~torch.isin(order, train)]         # all the others
x, topic, A = x.to(device), topic.to(device), A.to(device)

nets = {"plain average": Network(1433, 7, attention=False).to(device),
        "attention": Network(1433, 7, attention=True).to(device)}
opts = {name: torch.optim.Adam(net.parameters(), lr=0.005,
                               weight_decay=5e-4)
        for name, net in nets.items()}

# ---- live: the share of papers with the right topic
fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
ax.set(xlim=(0, 200), ylim=(0, 100), xlabel="training step",
       ylabel=f"% right on {len(test):,} other papers")
lines = {name: ax.plot([], [], color=c, lw=3, label=name)[0]
         for name, c in zip(nets, [LAVENDER, YELLOW])}
ax.legend(loc="lower right")
steps, history = [], {name: [] for name in nets}
for step in range(201):
    for name, net in nets.items():
        if step % 10 == 0:
            net.eval()
            with torch.no_grad():
                right = (net(x, A).argmax(dim=1) == topic)[test]
            history[name].append(100 * right.float().mean().item())
        net.train()
        loss = F.cross_entropy(net(x, A)[train], topic[train])
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
    if step % 10 == 0:
        steps.append(step)
        for name in nets:
            lines[name].set_data(steps, history[name])
        refresh(fig)

for name in nets:
    print(f"{name:14s} {history[name][-1]:.1f}% right")

# ---- how many links connect two papers of the same topic?
i, j = A.nonzero().T
links = i != j
same = (topic[i] == topic[j])[links].float().mean().item()
print(f"links between papers of the same topic: {100 * same:.0f}%")
fig.savefig(HERE / "papers.png", dpi=110)
plt.show()             # keep the window open until it is closed
