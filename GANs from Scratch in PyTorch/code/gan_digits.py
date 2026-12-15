from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
PLOT_EVERY = 100       # redraw every 100 steps (larger = faster)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)

torch.manual_seed(0)

# ---- data: 10,000 handwritten digits, shrunk from 28x28 to 16x16 pixels
mnist = MNIST(root=HERE / "data", train=True, download=True)
x = mnist.data[:10000].float().unsqueeze(1) / 255   # (10000,1,28,28), 0..1
x = F.interpolate(x, size=(16, 16), mode="area")     # average each area
X = (x.view(-1, 256) * 2 - 1).to(device)             # 256 numbers, -1..1

# ---- the two networks
G = nn.Sequential(
    nn.Linear(32, 256), nn.ReLU(),
    nn.Linear(256, 256), nn.ReLU(),
    nn.Linear(256, 256), nn.Tanh())       # 32 numbers -> 256 pixels, -1..1

D = nn.Sequential(
    nn.Linear(256, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 1))                    # 256 pixels -> one logit

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
ones, zeros = torch.ones(128, 1), torch.zeros(128, 1)

z_watch = torch.randn(16, 32)             # 16 fixed noise vectors
history = {}

# ---- live: the window (left: 16 fakes; right: 16 real digits and the losses)
def sheet(images):
    """16 images of 256 numbers -> one 4 x 4 picture, with a 1-pixel gap."""
    tiles = F.pad(images.view(16, 16, 16), (0, 1, 0, 1), value=-1.0)
    picture = tiles.view(4, 4, 17, 17).permute(0, 2, 1, 3).reshape(68, 68)
    return picture.cpu().numpy()

fig = plt.figure(figsize=(14, 7.5), layout="constrained")
axes = fig.subplot_mosaic([["fake", "real"], ["fake", "loss"]],
                           width_ratios=[1.15, 1])
with torch.no_grad():
    fake_image = axes["fake"].imshow(sheet(G(z_watch)), cmap=FAKE_MAP,
                                     vmin=-1, vmax=1)
axes["real"].imshow(sheet(X[:16]), cmap=REAL_MAP, vmin=-1, vmax=1)
axes["real"].set_title("real training digits (16 x 16 pixels)")
for name in ("fake", "real"):
    axes[name].set(xticks=[], yticks=[])
axes["fake"].set_xlabel("16 fakes: the same 16 noise vectors at every step")
line_D, line_G = loss_axes(axes["loss"], 20000, 5)
steps, losses_D, losses_G = [], [], []

# ---- training: the same game as before
for step in range(20001):
    real = X[torch.randint(0, len(X), (128,))]
    fake = G(torch.randn(128, 32))

    loss_D = bce(D(real), ones) + bce(D(fake.detach()), zeros)
    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    loss_G = bce(D(fake), ones)
    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()

    if step in (0, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000):
        with torch.no_grad():
            history[step] = G(z_watch).view(16, 16, 16)
    if step % 2000 == 0:
        print(f"step {step:5d}   loss_D {loss_D.item():.3f}"
              f"   loss_G {loss_G.item():.3f}")

    if step % PLOT_EVERY == 0:
        with torch.no_grad():
            fake_image.set_data(sheet(G(z_watch)))
        steps.append(step)
        losses_D.append(loss_D.item())
        losses_G.append(loss_G.item())
        line_D.set_data(steps, losses_D)
        line_G.set_data(steps, losses_G)
        axes["fake"].set_title(f"training step {step:,}", color=YELLOW,
                               fontsize=18, weight="bold")
        refresh(fig)

torch.save(G.state_dict(), HERE / "generator.pt")
torch.save(history, HERE / "digits_history.pt")
fig.savefig(HERE / "digits_result.png", dpi=110)
plt.show()             # keep the window open until it is closed
