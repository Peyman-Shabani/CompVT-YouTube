import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from autoencoder import *
from live_style import *

STEPS, SIZES = 6000, [2, 8, 32]                 # numbers in the middle

X, _ = load(train=True)
X_new, y_new = load(train=False)
torch.manual_seed(0)
nets = {k: Autoencoder(k).to(device) for k in SIZES}
opts = {k: torch.optim.Adam(net.parameters(), lr=0.001)
        for k, net in nets.items()}

# ---- live: the same ten new digits, before and after the squeeze
show = X_new[[(y_new == d).nonzero()[1].item() for d in range(10)]]
fig, axes = plt.subplots(4, 10, figsize=(13, 5.6), layout="constrained")
images = [[ax.imshow(torch.zeros(28, 28), cmap="gray", vmin=0, vmax=1)
           for ax in row] for row in axes]
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
for row, name in zip(axes, ["original"] + [f"{k} numbers" for k in SIZES]):
    row[0].set_ylabel(name)
for image, digit in zip(images[0], show):
    image.set_data(digit.view(28, 28).cpu())

for step in range(STEPS + 1):
    if step % 100 == 0:
        with torch.no_grad():
            for row, k in zip(images[1:], SIZES):
                for image, digit in zip(row, nets[k](show)):
                    image.set_data(digit.view(28, 28).cpu())
        fig.suptitle(f"step {step}")
        refresh(fig)
    x = X[torch.randint(0, len(X), (128,), device=device)]
    for k in SIZES:
        loss = F.mse_loss(nets[k](x), x)        # the target is the input
        opts[k].zero_grad()
        loss.backward()
        opts[k].step()

nothing = F.mse_loss(X.mean(dim=0).expand_as(X_new), X_new).item()
print(f"always the average picture: error {nothing:.4f}")
for k in SIZES:
    with torch.no_grad():
        error = F.mse_loss(nets[k](X_new), X_new).item()
    print(f"{k:2d} numbers: error {error:.4f}"
          f"   {784 / k:.0f} times smaller")
    torch.save(nets[k].state_dict(), HERE / f"net_{k}.pt")
fig.savefig(HERE / "train.png", dpi=110)
plt.show()             # keep the window open until it is closed
