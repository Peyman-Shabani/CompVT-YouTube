from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from bayesopt import search
from live_style import *

HERE = Path(__file__).parent
data = load_digits()
order = np.random.default_rng(0).permutation(len(data.data))
X = torch.tensor(data.data[order] / 16, dtype=torch.float32)
Y = torch.tensor(data.target[order]).long()

# ---- one test: train a network with these settings, and grade it
def grade(s):
    rate = 10 ** (-4 + 4 * s[0])        # learning rate: 0.0001 ... 1
    push = 0.99 * s[1]                  # momentum:      0 ... 0.99
    decay = 10 ** (-6 + 5 * s[2])       # weight decay:  0.000001 ... 0.1

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64),
                        nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.SGD(net.parameters(), rate, push, weight_decay=decay)
    for step in range(300):
        i = torch.randint(0, 1000, (64,))
        loss = F.cross_entropy(net(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        wrong = F.cross_entropy(net(X[1000:]), Y[1000:]).item()
    if not wrong < 3:                   # the training went out of control
        wrong = 3
    return -np.log10(wrong)

def random_search(test, size, tries, seed):
    x = np.random.default_rng(seed).random((tries, size))
    return x, np.array([test(s) for s in x])

if __name__ == "__main__":
    TRIES, RUNS = 25, 10
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.set(xlabel="networks trained", ylabel="score of the best network so far")
    for name, color in (("random search", LAVENDER),
                        ("Bayesian optimization", YELLOW)):
        best = []
        for seed in range(RUNS):
            if color == YELLOW:
                x, y = search(grade, 3, TRIES, first=5, seed=seed)
            else:
                x, y = random_search(grade, 3, TRIES, seed)
            best.append(np.maximum.accumulate(y))
        average = np.mean(best, 0)
        ax.plot(range(1, TRIES + 1), average, color=color, lw=3, label=name)
        ax.legend()
        refresh(fig)
        print(f"{name:22} after 10: {average[9]:.2f}   after 25: {average[-1]:.2f}")
    fig.savefig(HERE / "tune.png", dpi=110)
    plt.show()         # keep the window open until it is closed
