from pathlib import Path
import torch
import matplotlib.pyplot as plt
from noise import load
from diffusion import practice, create, STEPS
from unet import UNet
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN, BATCH = 6000, 128

torch.manual_seed(0)
X, y = load(device)
net = UNet(STEPS).to(device)
opt = torch.optim.Adam(net.parameters(), lr=0.001)
want = torch.arange(10, device=device).repeat(4)    # 4 of every digit
fig, axes = plt.subplots(4, 10, figsize=(11, 4.8), layout="constrained")

def draw(x, title):
    for ax, p in zip(axes.flat, x[:, 0].cpu()):
        ax.clear()
        ax.imshow(p, cmap="gray", vmin=-1, vmax=1)
        ax.axis("off")
    fig.suptitle(title)
    refresh(fig)

for step in range(TRAIN + 1):
    if step % 1000 == 0:
        x = create(net, (40, 1, 28, 28), want, device=device)
        draw(x, f"after {step:,} training steps")
    i = torch.randint(0, len(X), (BATCH,), device=device)
    loss = practice(net, X[i], y[i])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 1000 == 0:
        print(f"step {step:5}   error {loss.item():.3f}")

torch.save(net.state_dict(), HERE / "digits.pt")
create(net, (40, 1, 28, 28), want, device=device,
       show=lambda x, t: draw(x, f"step {t}") if t % 5 == 0 else None)
fig.savefig(HERE / "digits.png", dpi=110)
plt.show()             # keep the window open until it is closed
