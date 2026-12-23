import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from live_style import *
from networks import *

STEPS, BATCH = 5000, 64

X, y = load(train=True)
X_val, y_val = X[50000:], y[50000:]             # 10,000 for validation
X_test, y_test = load(train=False)

torch.manual_seed(0)
nets = {"plain": plain_network(), "cnn": conv_network()}
opts = {name: torch.optim.Adam(net.parameters(), lr=0.001)
        for name, net in nets.items()}

def train_step(net, opt, pictures, labels):
    net.train()
    scores = net(pictures)                      # 1. guess
    loss = nn.functional.cross_entropy(scores, labels)  # 2. how wrong?
    opt.zero_grad()
    loss.backward()                             # 3. who is responsible?
    opt.step()                                  # 4. improve a little

# ---- live: mistakes, and the 16 filters of the first layer
fig = plt.figure(figsize=(13, 6), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.5, 1])
ax = left.subplots()
lines = {name: ax.plot([], [], color=c, lw=2, label=name)[0]
         for name, c in zip(nets, [LAVENDER, YELLOW])}
ax.set(xlim=(0, STEPS), ylim=(0, 1000), xlabel="training step",
       ylabel="mistakes on 10,000 validation digits")
ax.legend()
images = [a.imshow(torch.zeros(3, 3), cmap=W_MAP, vmin=-0.6, vmax=0.6)
          for a in right.subplots(4, 4).flat]
for image in images:
    image.axes.set(xticks=[], yticks=[])
right.suptitle("the 16 filters of the first layer")

history, steps, filters = {name: [] for name in nets}, [], []
for step in range(STEPS + 1):
    if step % 100 == 0:
        steps.append(step)
        for name, net in nets.items():
            history[name].append(mistakes(net, X_val, y_val))
            lines[name].set_data(steps, history[name])
        filters.append(nets["cnn"][0].weight.detach().cpu()[:, 0].clone())
        for image, f in zip(images, filters[-1]):
            image.set_data(f)
        ax.set_title(f"step {step}")
        refresh(fig)
    i = torch.randint(0, 50000, (BATCH,), device=device)
    for name in nets:                           # the same digits for both
        train_step(nets[name], opts[name], X[i], y[i])

for name, net in nets.items():
    print(f"{name:6s} {count_weights(net):7,} weights"
          f"   {mistakes(net, X_test, y_test)} mistakes on 10,000 test digits")
    torch.save(net.state_dict(), HERE / f"{name}_net.pt")
torch.save((steps, history, filters), HERE / "history.pt")
fig.savefig(HERE / "train_cnn.png", dpi=110)
plt.show()             # keep the window open until it is closed
