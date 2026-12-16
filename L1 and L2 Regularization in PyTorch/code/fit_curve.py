import math
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)     # extra precision

# ---- data: noisy points on a sine curve
def make_data(x):
    return x, torch.sin(math.pi * x) + 0.2 * torch.randn(len(x))

x_train, y_train = make_data(torch.linspace(-1, 1, 10))
x_val, y_val = make_data(torch.rand(200) * 2 - 1)      # 200 new points

# ---- the model: a polynomial of degree 9 (10 weights)
def features(x):
    return torch.stack([x ** k for k in range(10)], dim=1)

def error(w, x, y):
    return ((features(x) @ w - y) ** 2).mean()

# ---- the weights that minimize:  error + lam * (w ** 2).sum()
def fit(lam):
    X = features(x_train)
    penalty = lam * torch.eye(10)
    penalty[0, 0] = 0                      # w[0] is the bias: no penalty
    return torch.linalg.solve(X.T @ X / 10 + penalty, X.T @ y_train / 10)

# ---- live: the window (left: the curve; right: the errors)
fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(14, 6.5),
                                 layout="constrained")
xs = torch.linspace(-1, 1, 400)
ax.plot(xs, torch.sin(math.pi * xs), color=GREY, ls="--", label="truth")
ax.scatter(x_train, y_train, s=70, color=WHITE, zorder=3,
           label="10 training points")
curve, = ax.plot([], [], color=YELLOW, lw=3, label="the model")
ax.set(xlim=(-1.02, 1.02), ylim=(-2.5, 2.5))
ax.legend(loc="upper left")
line_train, = ax_err.plot([], [], "o-", color=LAVENDER, label="training")
line_val, = ax_err.plot([], [], "o-", color=YELLOW, label="validation")
ax_err.set(xscale="log", yscale="log", xlim=(5e-9, 20), ylim=(1e-5, 10),
           xlabel="lambda", title="error")
ax_err.legend(loc="lower right")

# ---- try many values of lambda
lams = [0.0] + [10 ** (k / 4) for k in range(-32, 5)]  # 0, then 1e-8 to 10
results = []
for lam in lams:
    w = fit(lam)
    train = error(w, x_train, y_train).item()
    val = error(w, x_val, y_val).item()
    results.append((lam, train, val, w))
    if len(results) % 4 == 2 or lam == 0:
        print(f"lambda {lam:7.0e}   training {train:.4f}"
              f"   validation {val:.3f}   largest weight {w.abs().max():.1f}")

    curve.set_data(xs, features(xs) @ w)
    ax.set_title(f"lambda = {lam:.1e}", color=YELLOW, fontsize=18)
    line_train.set_data(*zip(*[(r[0], r[1]) for r in results]))
    line_val.set_data(*zip(*[(r[0], r[2]) for r in results]))
    refresh(fig, 0.2)

# ---- keep the lambda with the smallest validation error
lam, train, val, w = min(results, key=lambda r: r[2])
print(f"best:  {lam:7.0e}   training {train:.4f}"
      f"   validation {val:.3f}   largest weight {w.abs().max():.1f}")
curve.set_data(xs, features(xs) @ w)
ax.set_title(f"best lambda = {lam:.1e}", color=YELLOW, fontsize=18)
ax_err.axvline(lam, color=WHITE, ls=":")
torch.save(results, HERE / "curve_results.pt")
fig.savefig(HERE / "curve.png", dpi=110)
plt.show()             # keep the window open until it is closed
