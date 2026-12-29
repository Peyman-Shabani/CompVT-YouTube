import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from autoencoder import *
from live_style import *

def add_noise(x):
    return (x + 0.5 * torch.randn_like(x)).clamp(0, 1)

X, _ = load(train=True)
X_new, y_new = load(train=False)
torch.manual_seed(0)
net = Autoencoder(32).to(device)
opt = torch.optim.Adam(net.parameters(), lr=0.001)

for step in range(6001):
    x = X[torch.randint(0, len(X), (128,), device=device)]
    loss = F.mse_loss(net(add_noise(x)), x)     # noisy in, clean out
    opt.zero_grad()
    loss.backward()
    opt.step()

noisy = add_noise(X_new)
with torch.no_grad():
    clean = net(noisy)
print(f"error before: {F.mse_loss(noisy, X_new).item():.3f}")
print(f"error after:  {F.mse_loss(clean, X_new).item():.3f}")

fig, axes = plt.subplots(3, 10, figsize=(13, 4.3), layout="constrained")
for k in range(10):
    for ax, x in zip(axes[:, k], [X_new[k], noisy[k], clean[k]]):
        ax.imshow(x.view(28, 28).cpu(), cmap="gray", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[])
for ax, name in zip(axes[:, 0], ["original", "noisy", "cleaned"]):
    ax.set_ylabel(name)
fig.savefig(HERE / "denoise.png", dpi=110)
plt.show()             # keep the window open until it is closed
