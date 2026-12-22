from pathlib import Path
import torch
import matplotlib.pyplot as plt
from live_style import *
from train_norm import *

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---- the test digits, 100 at a time, in two different orders
mixed = torch.randperm(10000, device=device)    # all kinds of digits together
sorted_ = y_test.argsort()                      # first all 0s, then all 1s ...

@torch.no_grad()
def test(net, order):
    wrong = 0
    for i in order.split(100):
        wrong += (net(X_test[i]).argmax(dim=1) != y_test[i]).sum().item()
    return wrong

# ---- the trained networks (run train_norm.py first)
result = {}
for name in ["batch", "layer"]:
    net = new_network(NORMS[name])
    saved = torch.load(HERE / f"{name}_net.pt", map_location=device)
    net.load_state_dict(saved)
    net.train()                                 # forgot net.eval()
    forgot = [test(net, mixed), test(net, sorted_)]
    net.load_state_dict(saved)
    net.eval()                                  # correct
    result[name] = forgot + [test(net, mixed), test(net, sorted_)]
    print(f"{name} norm   forgot eval(): mixed {forgot[0]}, sorted {forgot[1]}"
          f"   with eval(): mixed {result[name][2]}, sorted {result[name][3]}")

labels = ["forgot eval()\nmixed", "forgot eval()\nsorted",
          "net.eval()\nmixed", "net.eval()\nsorted"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained",
                         sharey=True)
for ax, (name, r), color in zip(axes, result.items(), [YELLOW, LAVENDER]):
    ax.bar_label(ax.bar(labels, r, color=color), color=WHITE)
    ax.set(title=f"{name} norm", ylabel="mistakes on 10,000 test digits")
fig.savefig(HERE / "eval_bug.png", dpi=110)
plt.show()             # keep the window open until it is closed
