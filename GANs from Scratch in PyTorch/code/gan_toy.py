import sys, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
PLOT_EVERY = 50        # redraw every 50 steps (larger = faster)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.manual_seed(seed)

# ---- real data: 8 small clusters on a circle of radius 2
angles = torch.arange(8) * 2 * math.pi / 8
centres = 2 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)

def real_batch(n):
    k = torch.randint(0, 8, (n,))     # a random cluster per sample
    return centres[k] + 0.05 * torch.randn(n, 2)   # + a little noise

# ---- the two networks
def mlp(n_in, n_out):
    return nn.Sequential(
        nn.Linear(n_in, 128), nn.LeakyReLU(0.2),
        nn.Linear(128, 128), nn.LeakyReLU(0.2),
        nn.Linear(128, 128), nn.LeakyReLU(0.2),
        nn.Linear(128, n_out))

G = mlp(2, 2)    # generator: 2 random numbers -> a point (x, y)
D = mlp(2, 1)    # discriminator: a point -> one score (logit)

opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
ones, zeros = torch.ones(256, 1), torch.zeros(256, 1)

# ---- to watch training: fixed noise, and a grid of points
z_watch = torch.randn(1000, 2)
g = torch.linspace(-3, 3, 61)
grid = torch.cartesian_prod(g, g).flip(1)    # 61 x 61 points, (x, y)
history = {}

# ---- live: the window (left: the points; right: the losses)
# The real points shown use their own random generator, so drawing them
# does not change the random numbers that training uses.
rng = np.random.default_rng(123)
real_show = (centres.cpu().numpy()[rng.integers(0, 8, 400)]
             + 0.05 * rng.standard_normal((400, 2)))

fig, (ax, ax_loss) = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
image = ax.imshow(np.zeros((61, 61)), origin="lower",
                  extent=(-3.05, 3.05, -3.05, 3.05), interpolation="bilinear",
                  cmap=D_MAP, vmin=0.15, vmax=0.75)
ax.scatter(*real_show.T, s=8, color=WHITE, label="real")
fakes_plot = ax.scatter([], [], s=8, color=YELLOW,
                        label="fake (1,000 fixed noise vectors)")
ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[])
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.09),
          ncols=2, frameon=False)
fig.colorbar(image, ax=ax, shrink=0.7,
             label="D = P(real)      dark: says fake, purple: says real")
line_D, line_G = loss_axes(ax_loss, 10000, 2)
ax_loss.axhline(2 * math.log(2), color=LAVENDER, ls=":", lw=1)
ax_loss.axhline(math.log(2), color=YELLOW, ls=":", lw=1)
ax_loss.text(150, 0.04, "dotted: the losses if D said 1/2 everywhere",
             color=GREY)
steps, losses_D, losses_G = [], [], []

# ---- training
for step in range(10001):
    real = real_batch(256)
    fake = G(torch.randn(256, 2))

    # 1) train the discriminator: real -> 1, fake -> 0
    loss_D = bce(D(real), ones) + bce(D(fake.detach()), zeros)
    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    # 2) train the generator: make D say 1 for the fakes
    loss_G = bce(D(fake), ones)
    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()

    if step % 250 == 0:
        with torch.no_grad():
            history[step] = (G(z_watch), torch.sigmoid(D(grid)))
    if step % 1000 == 0:
        print(f"step {step:5d}   loss_D {loss_D.item():.3f}"
              f"   loss_G {loss_G.item():.3f}")

    if step % PLOT_EVERY == 0:
        with torch.no_grad():
            fakes_plot.set_offsets(G(z_watch).cpu().numpy())
            image.set_data(torch.sigmoid(D(grid)).view(61, 61).cpu().numpy())
        steps.append(step)
        losses_D.append(loss_D.item())
        losses_G.append(loss_G.item())
        line_D.set_data(steps, losses_D)
        line_G.set_data(steps, losses_G)
        ax.set_title(f"training step {step:,}", color=YELLOW,
                     fontsize=18, weight="bold")
        refresh(fig)

# ---- how many of the 8 clusters did the generator cover?
with torch.no_grad():
    pts = G(torch.randn(2000, 2))
dist = torch.cdist(pts, centres)     # each fake to each centre
near = dist.min(dim=1)               # nearest centre, and its distance
is_covered = [bool(((near.indices == c) & (near.values < 0.3)).sum() >= 40)
              for c in range(8)]
print("clusters covered:", sum(is_covered), "of 8")
torch.save(history, HERE / f"toy_history_seed{seed}.pt")

# ---- live: circle every cluster (yellow = covered, red = missed)
for (cx, cy), ok in zip(centres.tolist(), is_covered):
    ax.add_patch(plt.Circle((cx, cy), 0.3, fill=False, lw=2,
                            color=YELLOW if ok else RED))
ax.set_title(f"seed {seed}: {sum(is_covered)} of 8 clusters covered",
             color=YELLOW if all(is_covered) else RED,
             fontsize=18, weight="bold")
fig.savefig(HERE / f"toy_result_seed{seed}.png", dpi=110)
plt.show()             # keep the window open until it is closed
