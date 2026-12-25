from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from fruit import *
from live_style import *

HERE = Path(__file__).parent

# ---- how mixed is a group? 0 = only one kind, 0.5 = half and half
def gini(y):
    p = np.mean(y)                              # share of lemons
    return 2 * p * (1 - p)

# ---- try every question, and keep the best one
def best_question(X, y):
    best = (gini(y), None, None)
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        for limit in (values[:-1] + values[1:]) / 2:
            left = X[:, feature] < limit
            mixed = (left.mean() * gini(y[left])
                     + (~left).mean() * gini(y[~left]))
            if mixed < best[0]:
                best = (mixed, feature, limit)
    return best

# ---- ask, split, and do the same for both groups
def grow(X, y, depth):
    mixed, feature, limit = best_question(X, y)
    if depth == 0 or feature is None:
        return np.mean(y)                       # a leaf: share of lemons
    left = X[:, feature] < limit
    return (feature, limit,
            grow(X[left], y[left], depth - 1),
            grow(X[~left], y[~left], depth - 1))

def ask(tree, x):
    while isinstance(tree, tuple):              # until we reach a leaf
        feature, limit, left, right = tree
        tree = left if x[feature] < limit else right
    return tree

def predict(tree, X):
    return np.array([ask(tree, x) for x in X])

def accuracy(p, y):
    return 100 * np.mean((p > 0.5) == y)

if __name__ == "__main__":
    mixed, feature, limit = best_question(X, y)
    print("first question:", ["size", "sweetness"][feature],
          f"< {limit:.1f} ?   mixed {gini(y):.2f} -> {mixed:.2f}")
    fig, ax = plt.subplots(figsize=(7, 6.5), layout="constrained")
    for depth in [1, 2, 3, 5, 20]:
        tree = grow(X, y, depth)
        old = accuracy(predict(tree, X), y)
        new = accuracy(predict(tree, X_new), y_new)
        print(f"depth {depth:2d}   known fruit {old:5.1f}%"
              f"   new fruit {new:5.1f}%")
        show_regions(ax, lambda q: predict(tree, q), X, y, f"depth {depth}")
        refresh(fig, 1)
    fig.savefig(HERE / "tree.png", dpi=110)
    plt.show()         # keep the window open until it is closed
