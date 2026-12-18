import sys
from pathlib import Path
import networkx as nx
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from live_style import *
from gnn import mean_matrix, GNN

HERE = Path(__file__).parent
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# ---- data: 34 members, 78 friendships, and the side each one joined
G = nx.karate_club_graph()
n = G.number_of_nodes()
club = [G.nodes[k]["club"] for k in range(n)]
side = torch.tensor([0 if c == "Mr. Hi" else 1 for c in club])
known = [0, 33]                     # the instructor and the administrator
others = [k for k in range(n) if k not in known]

x = torch.eye(n)                    # nothing about a member, only an ID
graphs = {"with friendships": mean_matrix(G.edges(), n),
          "without friendships": torch.eye(n)}   # each sees only itself

# ---- live: the club, coloured by the predicted side
fig, (ax_g, ax_c) = plt.subplots(1, 2, figsize=(13, 5.5),
                                 layout="constrained")
pos = nx.spring_layout(G, seed=3)
nx.draw_networkx_edges(G, pos, ax=ax_g, edge_color=GREY, alpha=0.4)
rings = [3 if k in known else 0 for k in range(n)]
dots = nx.draw_networkx_nodes(G, pos, ax=ax_g, node_size=260,
                              edgecolors=WHITE, linewidths=rings)
SIDES = LinearSegmentedColormap.from_list("s", [LAVENDER, YELLOW])
ax_g.axis("off")
ax_c.set(xlim=(0, 200), ylim=(0, 32), xlabel="training step",
         title="members on the correct side (of 32)")
lines = {name: ax_c.plot([], [], color=col, lw=2.5, label=name)[0]
         for name, col in zip(graphs, [YELLOW, GREY])}
ax_c.legend(loc="lower right")

# ---- train the same network twice: with and without the friendships
torch.manual_seed(seed)
nets = {name: GNN([n, 16, 2]) for name in graphs}
opts = {name: torch.optim.Adam(nets[name].parameters(),
                               lr=0.01, weight_decay=5e-4)
        for name in graphs}
history = {name: [] for name in graphs}
outs = {}

for step in range(201):
    for name, P in graphs.items():
        out = nets[name](x, P)
        outs[name] = out.detach()
        right = (out.argmax(dim=1) == side)[others].sum().item()
        history[name].append(right)
        loss = F.cross_entropy(out[known], side[known])
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
    if step % 5 == 0:
        # 0 = the instructor's side, 1 = the administrator's side
        prob = outs["with friendships"].softmax(dim=1)[:, 1]
        dots.set_facecolor(SIDES(1 - prob.numpy()))
        ax_g.set_title(f"step {step}")
        for name in graphs:
            lines[name].set_data(range(step + 1), history[name])
        refresh(fig)

for name in graphs:
    print(f"{name:20s} correct side: {history[name][-1]} of 32")
torch.save(history, HERE / f"karate_seed{seed}.pt")
fig.savefig(HERE / f"karate_seed{seed}.png", dpi=110)
plt.show()
