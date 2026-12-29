from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from gat import MeanLayer, AttentionLayer
from live_style import *

HERE = Path(__file__).parent

# ---- every question has 6 friends: 2 experts and 4 who only guess
def make_questions(n, seed):
    g = torch.Generator().manual_seed(seed)
    truth = torch.randint(0, 2, (n,), generator=g)      # yes = 1, no = 0
    x = torch.zeros(7 * n, 2)                   # says yes or no, badge
    A = torch.eye(7 * n)
    for q in range(n):
        friends = range(n + 6 * q, n + 6 * q + 6)
        says = torch.randint(0, 2, (6,), generator=g)   # a random guess
        says[:2] = truth[q]                     # the experts know it
        for k, friend in enumerate(friends):
            x[friend, 0] = 2 * says[k] - 1      # +1 = yes, -1 = no
            x[friend, 1] = float(k < 2)         # 1 = has a badge
            A[q, friend] = 1                    # the question asks them
    return x, A, truth

x, A, truth = make_questions(200, seed=0)       # to learn from
x_new, A_new, truth_new = make_questions(1000, seed=1)      # the exam

torch.manual_seed(0)
nets = {"plain average": MeanLayer(2, 2), "attention": AttentionLayer(2, 2)}
opts = {name: torch.optim.Adam(net.parameters(), lr=0.03)
        for name, net in nets.items()}
history = {name: [] for name in nets}

# ---- live: the score, and how much each friend counts
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
for step in range(201):
    for name, net in nets.items():
        loss = F.cross_entropy(net(x, A)[:200], truth)
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
        if step % 5 == 0:
            with torch.no_grad():
                answer = net(x_new, A_new)[:1000].argmax(dim=1)
            right = (answer == truth_new).float().mean().item()
            history[name].append(100 * right)
    if step % 5 == 0:
        weight = nets["attention"].weight[0, 1000:1006].tolist()
        axes[0].clear()
        for name, color in zip(nets, [LAVENDER, YELLOW]):
            axes[0].plot(range(0, step + 1, 5), history[name],
                         color=color, lw=3, label=name)
        axes[0].set(ylim=(30, 105), xlabel="training step",
                    ylabel="% right on new questions")
        axes[0].legend(loc="lower right")
        axes[1].clear()
        axes[1].bar(list("123456"), weight,
                    color=[YELLOW] * 2 + [LAVENDER] * 4)
        axes[1].set(ylim=(0, 0.6), xlabel="friend (1 and 2 are experts)",
                    title="how much each friend counts")
        refresh(fig)

for name in nets:
    print(f"{name:14s} {history[name][-1]:.1f}% right")
print("attention:", [round(w, 2) for w in weight])
fig.savefig(HERE / "experts.png", dpi=110)
plt.show()             # keep the window open until it is closed
