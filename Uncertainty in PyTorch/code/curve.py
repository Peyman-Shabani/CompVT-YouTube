from pathlib import Path
import torch
import matplotlib.pyplot as plt
from unsure import *
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- 40 points in two groups, and nothing in between
x = torch.cat([torch.rand(20, 1) * 1.5 - 3, torch.rand(20, 1) * 1.5 + 1])
y = torch.sin(1.5 * x) + 0.1 * torch.randn(40, 1)
grid = torch.linspace(-5, 5, 300)[:, None]

one = make_net(1, 1)
team = [make_net(1, 1, drop=0.0) for _ in range(10)]
opts = [torch.optim.Adam(net.parameters(), lr=0.003) for net in [one] + team]

# ---- live: the average answer, and a band that shows the spread
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for step in range(1501):
    for net, opt in zip([one] + team, opts):
        net.train()
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if step % 50 == 0:
        answers = {"dropout": ask_with_dropout(one, grid),
                   "a team of 10": ask_team(team, grid)}
        for ax, (name, a) in zip(axes, answers.items()):
            mean, spread = a.mean(dim=0)[:, 0], a.std(dim=0)[:, 0]
            ax.clear()
            ax.fill_between(grid[:, 0], mean - 2 * spread, mean + 2 * spread,
                            color=PURPLE_BAND, alpha=0.6)
            ax.plot(grid[:, 0], mean, color=WHITE, lw=2.5)
            ax.scatter(x, y, color=YELLOW, zorder=3, s=25)
            ax.set(title=name, ylim=(-4, 4))
        refresh(fig)

for name, a in answers.items():
    s = a.std(dim=0)[:, 0]
    at = lambda v: s[(grid[:, 0] - v).abs().argmin()].item()
    print(f"{name:13s} near the points {at(2):.2f}   "
          f"in the gap {at(-0.2):.2f}   far outside {at(5):.2f}")
fig.savefig(HERE / "curve.png", dpi=110)
plt.show()             # keep the window open until it is closed
