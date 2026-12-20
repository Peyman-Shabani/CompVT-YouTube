from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- dropout from scratch
class MyDropout(nn.Module):
    def __init__(self, p=0.5, scale=True):
        super().__init__()
        self.p = p                              # the dropout rate
        self.scale = scale

    def forward(self, x):
        if not self.training:                   # using the network:
            return x                            # change nothing
        keep = torch.rand_like(x) >= self.p     # a new random mask
        x = x * keep
        if self.scale:
            x = x / (1 - self.p)                # make the rest stronger
        return x

# ---- a first look: ten neurons, all with output 1
x = torch.ones(10)
drop = MyDropout(p=0.5)
print("training:", drop(x).tolist())
print("training:", drop(x).tolist())
drop.eval()
print("using:   ", drop(x).tolist())

# ---- compare with PyTorch on a million outputs
x = torch.ones(1_000_000)
for name, layer in [("mine", MyDropout(0.3)), ("PyTorch", nn.Dropout(0.3))]:
    out = layer(x)
    print(f"{name:8s} off {(out == 0).float().mean():.3f}"
          f"   value if on {out.max():.4f}   average {out.mean():.3f}")

# ---- live: 100 neurons, and the total that the next layer receives
P, STEPS = 0.5, 200
x = torch.ones(100)
layers = {"with scaling": MyDropout(P),
          "without scaling": MyDropout(P, scale=False)}
totals = {name: [] for name in layers}

fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
image = ax.imshow(torch.zeros(10, 10), cmap="magma", vmin=0, vmax=2)
ax.set(xticks=[], yticks=[])
lines = {name: ax_t.plot([], [], color=c, lw=2, label=name)[0]
         for name, c in zip(layers, [YELLOW, LAVENDER])}
ax_t.axhline(100, color=WHITE, ls="--", label="all neurons on")
ax_t.set(xlim=(0, STEPS), ylim=(0, 160),
         xlabel="training step", title="total output")
ax_t.legend(loc="lower right")

for step in range(1, STEPS + 1):
    for name, layer in layers.items():
        out = layer(x)
        totals[name].append(out.sum().item())
        lines[name].set_data(range(step), totals[name])
        if name == "with scaling":
            image.set_data(out.view(10, 10))
    ax.set_title(f"step {step}: {(image.get_array() == 0).sum()} of 100 off")
    refresh(fig, 0.02)

for name, values in totals.items():
    print(f"{name:16s} average total {sum(values) / STEPS:.1f}")
fig.savefig(HERE / "my_dropout.png", dpi=110)
plt.show()             # keep the window open until it is closed
