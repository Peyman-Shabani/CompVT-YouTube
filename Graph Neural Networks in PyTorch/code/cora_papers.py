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

# ---- data: 2,708 papers, 7 topics, 5,278 links
words, topic, links, names = load_cora(HERE / "data")
n = len(topic)
x = words / words.sum(dim=1, keepdim=True)     # the words of each paper
graphs = {"with citations": mean_matrix(links, n),
          "without citations": torch.eye(n)}

# ---- only 20 labelled papers per topic: 140 in total
g = torch.Generator().manual_seed(seed)
order = torch.randperm(n, generator=g)
train = torch.cat([order[topic[order] == c][:20] for c in range(7)])
test = order[~torch.isin(order, train)]         # every other paper

x, topic = x.to(device), topic.to(device)
graphs = {name: P.to(device) for name, P in graphs.items()}

# ---- live: accuracy on the papers the network never saw labelled
fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
ax.set(xlim=(0, 200), ylim=(0, 1), xlabel="training step",
       title=f"topic right, on {len(test):,} unlabelled papers")
ax.axhline(1 / 7, color=GREY, lw=1, ls="--")    # guessing
lines = {name: ax.plot([], [], color=col, lw=2.5, label=name)[0]
         for name, col in zip(graphs, [YELLOW, LAVENDER])}
ax.legend(loc="lower right")

torch.manual_seed(seed)
nets = {name: GNN([1433, 16, 7], dropout=0.5).to(device)
        for name in graphs}
opts = {name: torch.optim.Adam(nets[name].parameters(),
                               lr=0.01, weight_decay=5e-4)
        for name in graphs}
history = {name: [] for name in graphs}

for step in range(201):
    for name, P in graphs.items():
        net = nets[name]
        net.eval()                              # dropout off
        with torch.no_grad():
            pred = net(x, P).argmax(dim=1)
        history[name].append((pred == topic)[test].float().mean().item())
        net.train()
        loss = F.cross_entropy(net(x, P)[train], topic[train])
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
    if step % 5 == 0:
        for name in graphs:
            lines[name].set_data(range(step + 1), history[name])
        refresh(fig)

for name in graphs:
    print(f"{name:18s} topic right: {history[name][-1]:.1%}")
torch.save(history, HERE / f"cora_seed{seed}.pt")
fig.savefig(HERE / f"cora_seed{seed}.png", dpi=110)
plt.show()
