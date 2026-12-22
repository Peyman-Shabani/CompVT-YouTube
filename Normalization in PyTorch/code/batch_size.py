from pathlib import Path
import torch
import matplotlib.pyplot as plt
from live_style import *
from train_norm import *

HERE = Path(__file__).parent
SIZES, RUNS, STEPS = [2, 4, 8, 16, 64], 3, 3000
KINDS = {"batch": YELLOW, "layer": LAVENDER}

# ---- live: one bar for each batch size, one dot for each run
fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
bars = {name: ax.bar([k + shift for k in range(len(SIZES))], [0] * len(SIZES),
                     width=0.38, color=color, label=f"{name} norm")
        for (name, color), shift in zip(KINDS.items(), [-0.2, 0.2])}
ax.set(xticks=range(len(SIZES)), xticklabels=SIZES, xlabel="batch size",
       ylabel="mistakes on 10,000 test digits")
ax.legend()

result = {name: torch.zeros(RUNS, len(SIZES)) for name in KINDS}
for run in range(RUNS):
    for k, size in enumerate(SIZES):
        for name in KINDS:
            torch.manual_seed(run)
            net = new_network(NORMS[name])
            opt = torch.optim.SGD(net.parameters(), lr=0.01)
            for _ in range(STEPS):
                train_step(net, opt, size)
            result[name][run, k] = mistakes(net, X_test, y_test)

            bar = bars[name][k]
            bar.set_height(result[name][:run + 1, k].mean())
            ax.plot(bar.get_x() + 0.19, result[name][run, k], "o", color=WHITE)
            ax.set_ylim(0, 1.1 * max(r.max() for r in result.values()))
            refresh(fig)

print("batch size ", SIZES)
for name, r in result.items():
    print(f"{name} norm ", r.mean(dim=0).round().int().tolist())
torch.save(result, HERE / "batch_size.pt")
fig.savefig(HERE / "batch_size.png", dpi=110)
plt.show()             # keep the window open until it is closed
