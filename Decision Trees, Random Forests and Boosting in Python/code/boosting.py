from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from live_style import *

HERE = Path(__file__).parent
rng = np.random.default_rng(0)

# ---- noisy points on a curve
x = np.sort(rng.uniform(0, 10, 150))
y = np.sin(x) + 0.3 * x + rng.normal(0, 0.25, 150)
X = x[:, None]
line = np.linspace(0, 10, 500)[:, None]

# ---- each small tree learns what is still missing
STEP = 0.2                                      # trust each tree a little
answer = np.full(150, y.mean())                 # start with the average
curve = np.full(500, y.mean())

fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
for n in range(1, 101):
    missing = y - answer                        # what is still wrong?
    tree = DecisionTreeRegressor(max_depth=2).fit(X, missing)
    answer += STEP * tree.predict(X)
    curve += STEP * tree.predict(line)
    if n in [1, 2, 3, 5, 10, 20, 30, 50, 75, 100]:
        print(f"{n:3d} trees   average error {np.abs(y - answer).mean():.2f}")
        axes[0].clear()
        axes[0].plot(x, y, "o", ms=4, color=LAVENDER)
        axes[0].plot(line, curve, lw=3, color=YELLOW)
        axes[0].set(title=f"{n} trees added together")
        axes[1].clear()
        axes[1].plot(x, y - answer, "o", ms=4, color=WHITE)
        axes[1].set(title="what is still missing", ylim=(-3, 3))
        refresh(fig)

fig.savefig(HERE / "boosting.png", dpi=110)
plt.show()             # keep the window open until it is closed
