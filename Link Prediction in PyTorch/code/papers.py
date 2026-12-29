import tarfile
import urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from links import *
from live_style import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- Cora: 2,708 papers, the words in each, and who cites whom
URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"

def load_cora(folder):
    if not (folder / "cora" / "cora.content").exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, folder / "cora.tgz")
        with tarfile.open(folder / "cora.tgz") as f:
            f.extractall(folder, filter="data")
    rows = [r.split("\t") for r in open(folder / "cora" / "cora.content")]
    number = {r[0]: k for k, r in enumerate(rows)}
    words = torch.tensor([[float(v) for v in r[1:-1]] for r in rows])
    A = torch.zeros(len(rows), len(rows))
    for line in open(folder / "cora" / "cora.cites"):
        i, j = (number[name] for name in line.split())
        if i != j:
            A[i, j] = A[j, i] = 1
    return F.normalize(words, dim=1), A         # every list has length 1

x, A = load_cora(HERE / "data")
hidden, known, seen = hide_links(A)
others = strangers(A, 5000)
net = Encoder(x.shape[1])
opt = torch.optim.Adam(net.parameters(), lr=0.01)

# ---- two simple rivals: neighbors in common, and words in common
def check(table):
    i, j = hidden.T
    k, l = others.T
    return exam(table[i, j], table[k, l])

rivals = {"neighbors in common": check(seen @ seen),
          "words in common": check(x @ x.T)}

fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
steps, history = [], []
for step in range(101):
    train_step(net, opt, x, seen, known)
    if step % 5 == 0:
        net.eval()
        with torch.no_grad():
            z = net(x, seen)
        steps.append(step)
        history.append(exam(score(z, hidden), score(z, others)))
        ax.clear()
        ax.plot(steps, history, color=YELLOW, lw=3, label="graph network")
        for (name, value), color in zip(rivals.items(), [LAVENDER, GREY]):
            ax.axhline(value, color=color, lw=3, label=name)
        ax.set(ylim=(45, 100), xlabel="training step",
               ylabel="% of hidden links ahead of a random pair")
        ax.legend(loc="lower right")
        refresh(fig)

for name, value in rivals.items():
    print(f"{name:20s} {value:.1f}%")
print(f"{'graph network':20s} {history[-1]:.1f}%")
fig.savefig(HERE / "papers.png", dpi=110)
plt.show()             # keep the window open until it is closed
