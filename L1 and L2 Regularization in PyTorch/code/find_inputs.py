from pathlib import Path
import torch
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- data: 100 inputs, but only the first 5 matter
w_true = torch.zeros(100)
w_true[:5] = torch.tensor([3.0, -2.0, 1.5, -1.0, 2.5])

def make_data(n):
    X = torch.randn(n, 100)
    return X, X @ w_true + torch.randn(n)              # + noise

X_train, y_train = make_data(80)
X_val, y_val = make_data(1000)
X_test, y_test = make_data(1000)

def error(w, X, y):
    return ((X @ w - y) ** 2).mean()

# ---- one training step of gradient descent
LR = 0.02

def step(w, l1=0.0, l2=0.0, soft=True):
    w.requires_grad_()
    loss = error(w, X_train, y_train) + l2 * (w ** 2).sum()
    if not soft:
        loss = loss + l1 * w.abs().sum()               # L1 in the loss
    grad, = torch.autograd.grad(loss, w)
    w = w.detach() - LR * grad
    if soft:                                           # L1 as a separate step
        w = torch.sign(w) * torch.clamp(w.abs() - LR * l1, min=0)
    return w

def train(steps=3000, **penalty):
    w = torch.zeros(100)
    for _ in range(steps):
        w = step(w, **penalty)
    return w

# ---- choose lambda on the validation data
lams = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
best_l2 = min(lams, key=lambda lam: error(train(l2=lam), X_val, y_val))
best_l1 = min(lams, key=lambda lam: error(train(l1=lam), X_val, y_val))
print(f"best lambda:   L2 {best_l2}   L1 {best_l1}")

models = {
    "no penalty": dict(),
    "L2": dict(l2=best_l2),
    "L1 in the loss": dict(l1=best_l1, soft=False),
    "L1 + soft threshold": dict(l1=best_l1),
}

# ---- live: the window (one row of 100 bars for each model)
fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True,
                         layout="constrained")
colors = [YELLOW] * 5 + [LAVENDER] * 95                # yellow = it matters
bars = {}
for ax, name in zip(axes, models):
    bars[name] = ax.bar(range(100), torch.zeros(100), color=colors)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set(ylim=(-3.2, 3.2), xlim=(-1, 100))
axes[-1].set_xlabel("input (yellow = the 5 that matter)")

# ---- train the four models side by side
weights = {name: torch.zeros(100) for name in models}
history = {name: [] for name in models}
for s in range(3001):
    if s % 50 == 0:
        for ax, name in zip(axes, models):
            w = weights[name]
            history[name].append(w.clone())
            for bar, value in zip(bars[name], w.tolist()):
                bar.set_height(value)
            ax.set_title(f"{name}:  {(w != 0).sum()} weights not zero")
        fig.suptitle(f"training step {s:,}", color=YELLOW, fontsize=16)
        refresh(fig)
    for name, penalty in models.items():
        weights[name] = step(weights[name], **penalty)

for name, w in weights.items():
    print(f"{name:20s} test error {error(w, X_test, y_test):5.2f}"
          f"   not zero {(w != 0).sum():3d}"
          f"   |w| > 0.01: {(w.abs() > 0.01).sum():3d}")
torch.save((models, history, weights), HERE / "inputs_history.pt")
fig.savefig(HERE / "inputs.png", dpi=110)
plt.show()             # keep the window open until it is closed
