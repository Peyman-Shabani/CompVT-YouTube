from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from rnn import RNN
from live_style import *

HERE = Path(__file__).parent
LETTERS = ".abcdefghijklmnopqrstuvwxyz"         # . = start and end
NAMES = (HERE / "names.txt").read_text().lower().split()
LONGEST = max(map(len, NAMES)) + 1

# ---- names as numbers: x = the letters, y = the next letters
def table(names):
    x = torch.zeros(len(names), LONGEST, dtype=torch.long)
    y = torch.full((len(names), LONGEST), -1)       # -1 = nothing here
    for i, name in enumerate(names):
        code = [LETTERS.index(c) for c in "." + name + "."]
        x[i, :len(code) - 1] = torch.tensor(code[:-1])
        y[i, :len(code) - 1] = torch.tensor(code[1:])
    return F.one_hot(x, 27).float(), y

class Writer(nn.Module):
    def __init__(self, memory=128):
        super().__init__()
        self.rnn = RNN(27, memory)
        self.guess = nn.Linear(memory, 27)

    def forward(self, x, h=None):
        notes, h = self.rnn(x, h)
        return self.guess(notes), h

@torch.no_grad()
def invent(net):
    name, h, letter = "", None, 0
    while len(name) < 15:
        x = F.one_hot(torch.tensor([[letter]]), 27).float()
        scores, h = net(x, h)
        chance = scores[0, 0].softmax(0)
        letter = torch.multinomial(chance, 1).item()
        if letter == 0:
            break
        name += LETTERS[letter]
    return name.capitalize()

def train(net, x, y, rounds=1000):
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for step in range(rounds + 1):
        i = torch.randint(0, len(x), (64,))
        scores, _ = net(x[i])
        loss = F.cross_entropy(scores.flatten(0, 1), y[i].flatten(),
                               ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            yield step, loss.item()

if __name__ == "__main__":
    torch.manual_seed(1)
    x, y = table(NAMES)
    net = Writer()
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.axis("off")
    for step, loss in train(net, x, y):
        new = [invent(net) for _ in range(6)]
        print(f"step {step:4}  loss {loss:.2f}  ", ", ".join(new), flush=True)
        ax.text(0, 1 - step / 1100, f"step {step:4}:  " + "   ".join(new),
                fontsize=15, color=YELLOW if step else GREY)
        refresh(fig)
    many = {invent(net) for _ in range(1000)} - {""}
    known = {n.capitalize() for n in NAMES}
    print(f"{len(many)} different names, {len(many - known)} of them new")
    fig.savefig(HERE / "names.png", dpi=110)
    plt.show()         # keep the window open until it is closed
