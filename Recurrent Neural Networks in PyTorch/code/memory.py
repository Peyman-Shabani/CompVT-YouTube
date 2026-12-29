from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from rnn import RNN
from lstm import LSTM
from live_style import *

HERE = Path(__file__).parent
STEPS = (5, 10, 20, 40, 80)

# ---- the first number is the message, all the others are noise
def make(n, steps):
    y = torch.randint(0, 2, (n,))
    x = torch.randn(n, steps, 1)
    x[:, 0, 0] = 2.0 * y - 1
    return x, y

def test(kind, steps, seed, rounds=1500):
    torch.manual_seed(seed)
    net, last = kind(1, 32), nn.Linear(32, 2)
    opt = torch.optim.Adam([*net.parameters(), *last.parameters()], 0.002)
    for _ in range(rounds):
        x, y = make(64, steps)
        loss = F.cross_entropy(last(net(x)[1]), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        x, y = make(2000, steps)
        return 100 * (last(net(x)[1]).argmax(1) == y).float().mean().item()

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.set(xlabel="steps between the message and the question",
           ylabel="right answers (%)", ylim=(40, 104))
    ax.axhline(50, color=GREY, ls="--", label="just guessing")
    for name, kind, color in (("simple RNN", RNN, LAVENDER),
                              ("LSTM", LSTM, YELLOW)):
        line, = ax.plot([], [], "o-", color=color, lw=3, label=name)
        ax.legend()
        right = []
        for steps in STEPS:
            runs = [test(kind, steps, seed) for seed in range(5)]
            right.append(sum(runs) / len(runs))
            line.set_data(STEPS[:len(right)], right)
            ax.set_xlim(0, 85)
            refresh(fig)
            print(f"{name:11} {steps:3} steps  {right[-1]:5.1f}% right",
                  [round(r) for r in runs], flush=True)
    fig.savefig(HERE / "memory.png", dpi=110)
    plt.show()         # keep the window open until it is closed
