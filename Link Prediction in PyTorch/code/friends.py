from pathlib import Path
import torch
import matplotlib.pyplot as plt
from links import *
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- a made-up town: 200 people, 4 clubs, and who knows whom
people, clubs = 200, 4
club = torch.randint(0, clubs, (people,))
same = club[:, None] == club[None, :]
chance = torch.where(same, 0.12, 0.005)
A = (torch.rand(people, people) < chance).float().triu(1)
A = A + A.T
x = torch.eye(people)               # we know nothing about the people

hidden, known, seen = hide_links(A)
others = strangers(A, 1000)
net = Encoder(people, 16)
opt = torch.optim.Adam(net.parameters(), lr=0.01)

# ---- live: every dot is a person, and friends move together
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
color = [[YELLOW, LAVENDER, WHITE, GREY][c] for c in club]
steps, history = [], []
for step in range(201):
    train_step(net, opt, x, seen, known)
    if step % 5 == 0:
        net.eval()
        with torch.no_grad():
            z = net(x, seen)
        steps.append(step)
        history.append(exam(score(z, hidden), score(z, others)))
        flat = z @ torch.pca_lowrank(z, 2)[2]   # 16 numbers -> 2
        axes[0].clear()
        axes[0].scatter(flat[:, 0], flat[:, 1], c=color, s=30)
        axes[0].set(title="every dot is a person")
        axes[1].clear()
        axes[1].plot(steps, history, color=YELLOW, lw=3)
        axes[1].set(ylim=(40, 100), xlabel="training step",
                    ylabel="% of hidden links ahead of a stranger")
        refresh(fig)

common = seen @ seen                # how many friends in common?
i, j = hidden.T
k, l = others.T
print(f"friends in common: {exam(common[i, j], common[k, l]):.1f}%")
print(f"graph network:     {history[-1]:.1f}%")
fig.savefig(HERE / "friends.png", dpi=110)
plt.show()             # keep the window open until it is closed
