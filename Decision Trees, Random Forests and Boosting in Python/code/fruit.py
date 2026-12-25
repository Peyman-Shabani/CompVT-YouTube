import numpy as np
from sklearn.datasets import make_moons

# ---- made-up fruit: size and sweetness, 1 = lemon, 0 = plum
def make_fruit(n, seed):
    X, y = make_moons(n, noise=0.32, random_state=seed)
    X = (X - [-1.9, -1.5]) / [4.8, 4.0] * 10    # both between 0 and 10
    return X.clip(0, 10), y

X, y = make_fruit(200, seed=1)                  # to learn from
X_new, y_new = make_fruit(5000, seed=2)         # to test with
