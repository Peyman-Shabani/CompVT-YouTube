import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from autoencoder import *
from live_style import *

# ---- learn from zeros only, then look for everything else
X, y = load(train=True)
X_new, y_new = load(train=False)
zeros = X[y == 0]
torch.manual_seed(0)
net = Autoencoder(8).to(device)
opt = torch.optim.Adam(net.parameters(), lr=0.001)
for step in range(3001):
    x = zeros[torch.randint(0, len(zeros), (128,), device=device)]
    loss = F.mse_loss(net(x), x)
    opt.zero_grad()
    loss.backward()
    opt.step()

# ---- a big error means: this does not look like anything I know
with torch.no_grad():
    error = ((net(X_new) - X_new) ** 2).mean(dim=1).cpu()
    limit = ((net(zeros) - zeros) ** 2).mean(dim=1).quantile(0.98).item()
strange = error > limit
print(f"zeros that raise an alarm:        "
      f"{strange[y_new == 0].float().mean():.1%}")
print(f"other digits that raise an alarm: "
      f"{strange[y_new != 0].float().mean():.1%}")

fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
bins = torch.linspace(0, 0.15, 80)
ax.hist(error[y_new == 0], bins, density=True, color=LAVENDER, label="zeros")
ax.hist(error[y_new != 0], bins, density=True, color=YELLOW, alpha=0.8,
        label="other digits")
ax.axvline(limit, color=WHITE, ls="--", label="limit")
ax.set(xlabel="error of the copy", yticks=[])
ax.legend()
fig.savefig(HERE / "strange.png", dpi=110)
plt.show()             # keep the window open until it is closed
