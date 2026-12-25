from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from fruit import *
from live_style import *

HERE = Path(__file__).parent
rng = np.random.default_rng(0)

# ---- every tree gets its own random copy of the data
def one_tree(X, y, seed):
    i = rng.integers(0, len(X), len(X))         # draw with repeats
    tree = DecisionTreeClassifier(
        max_features=1, random_state=seed)      # one random feature
    return tree.fit(X[i], y[i])

def vote(trees, X):
    votes = [tree.predict(X) for tree in trees]
    return np.mean(votes, axis=0)               # share that says lemon

# ---- live: more and more trees
trees, sizes, scores = [], [], []
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
for n in range(1, 201):
    trees.append(one_tree(X, y, seed=n))
    if n in [1, 2, 3, 5, 10, 20, 30, 50, 100, 150, 200]:
        p = vote(trees, X_new)
        sizes.append(n)
        scores.append(100 * np.mean((p > 0.5) == y_new))
        print(f"{n:3d} trees   new fruit {scores[-1]:.1f}%")
        show_regions(axes[0], lambda q: vote(trees, q), X, y, f"{n} trees")
        axes[1].clear()
        axes[1].plot(sizes, scores, "o-", color=YELLOW)
        axes[1].set(xlabel="number of trees", ylabel="% right on new fruit")
        refresh(fig)

fig.savefig(HERE / "forest.png", dpi=110)
plt.show()             # keep the window open until it is closed
