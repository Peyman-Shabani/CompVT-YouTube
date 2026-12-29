from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from graph_transformer import GraphTransformer, NeighborNetwork, distances
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)
people, colors = 12, 4

# ---- a circle: everyone knows the person on the left and on the right
A = torch.zeros(people, people)
for i in range(people):
    A[i, (i + 1) % people] = 1
    A[(i + 1) % people, i] = 1
dist = distances(A)

# ---- everyone gets a card. Which color is straight across?
def new_games(n):
    card = torch.randint(0, colors, (n, people))
    across = card.roll(people // 2, dims=1)
    return F.one_hot(card, colors).float(), across

nets = {"neighbors": NeighborNetwork(colors, colors, layers=6),
        "no map": GraphTransformer(colors, colors, use_map=False),
        "graph transformer": GraphTransformer(colors, colors)}
opts = {name: torch.optim.Adam(net.parameters(), lr=0.003)
        for name, net in nets.items()}

# ---- live: the share of right answers
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
steps, history = [], {name: [] for name in nets}
for step in range(401):
    x, across = new_games(64)
    for name, net in nets.items():
        info = A if name == "neighbors" else dist
        guess = net(x, info)
        loss = F.cross_entropy(guess.flatten(0, 1), across.flatten())
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
    if step % 10 == 0:
        steps.append(step)
        x, across = new_games(500)
        axes[0].clear()
        for (name, net), color in zip(nets.items(), [LAVENDER, GREY, YELLOW]):
            info = A if name == "neighbors" else dist
            with torch.no_grad():
                right = net(x, info).argmax(dim=-1) == across
            history[name].append(100 * right.float().mean().item())
            axes[0].plot(steps, history[name], color=color, lw=3, label=name)
        axes[0].set(ylim=(0, 105), xlabel="training step", ylabel="% right")
        axes[0].legend(loc="center right")
        weight = nets["graph transformer"].blocks[0].attention.weight
        axes[1].clear()                 # who does person 1 listen to?
        axes[1].bar(range(1, people + 1), weight[:, :, 0].mean(dim=(0, 1)),
                    color=YELLOW)
        axes[1].set(ylim=(0, 0.4), xlabel="person",
                    title="how much person 1 listens to each person")
        refresh(fig)

for name in nets:
    print(f"{name:18s} {history[name][-1]:.1f}% right")
fig.savefig(HERE / "circle.png", dpi=110)
plt.show()             # keep the window open until it is closed
