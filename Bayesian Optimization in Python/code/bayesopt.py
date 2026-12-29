import numpy as np
from scipy.stats import norm

# ---- how similar are two settings? 1 = the same, 0 = far apart
def similar(a, b, length):
    d = ((a[:, None] - b[None]) ** 2).sum(-1)
    return np.exp(-d / (2 * length ** 2))

# ---- the guess for new settings, and how unsure we are
def predict(x, y, new, length, noise=1e-3):
    mean, scale = y.mean(), y.std() + 1e-9
    K = similar(x, x, length) + noise * np.eye(len(x))
    k = similar(new, x, length)
    weights = np.linalg.solve(K, k.T).T
    guess = weights @ ((y - mean) / scale)
    unsure = np.sqrt(np.maximum(1 - (weights * k).sum(1), 1e-12))
    return mean + scale * guess, scale * unsure

# ---- how much better than the best could it be?
def promise(guess, unsure, best):
    gain = guess - best
    z = gain / unsure
    return gain * norm.cdf(z) + unsure * norm.pdf(z)

# ---- the search: all settings are scaled to 0 ... 1
def search(test, size, tries, first=3, length=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((first, size))
    y = np.array([test(q) for q in x])
    while len(x) < tries:
        new = rng.random((2000, size))
        guess, unsure = predict(x, y, new, length)
        pick = new[promise(guess, unsure, y.max()).argmax()]
        x = np.vstack([x, pick])
        y = np.append(y, test(pick))
    return x, y
