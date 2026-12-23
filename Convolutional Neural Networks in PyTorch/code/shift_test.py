import torch
import matplotlib.pyplot as plt
from live_style import *
from networks import *

nets = {"plain": plain_network(), "cnn": conv_network()}
for name, net in nets.items():                  # run train_cnn.py first
    net.load_state_dict(torch.load(HERE / f"{name}_net.pt",
                                   map_location=device))
X_test, y_test = load(train=False)

def shift(X, pixels):                           # move to the right
    out = torch.zeros_like(X)
    out[..., pixels:] = X[..., :X.shape[-1] - pixels]
    return out

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5),
                                  layout="constrained")
image = left.imshow(X_test[0, 0].cpu(), cmap="gray")
left.set(xticks=[], yticks=[])
lines = {name: right.plot([], [], "o-", color=c, lw=2, label=name)[0]
         for name, c in zip(nets, [LAVENDER, YELLOW])}
right.set(xlim=(-0.2, 4.2), ylim=(0, 8000),
          xticks=range(5), xlabel="pixels to the right",
          ylabel="mistakes on 10,000 test digits")
right.legend()

result = {name: [] for name in nets}
for pixels in range(5):
    moved = shift(X_test, pixels)
    image.set_data(moved[0, 0].cpu())
    left.set_title(f"moved by {pixels} pixels")
    for name, net in nets.items():
        result[name].append(mistakes(net, moved, y_test))
        lines[name].set_data(range(pixels + 1), result[name])
    print(pixels, {name: r[-1] for name, r in result.items()})
    refresh(fig, 0.8)

torch.save(result, HERE / "shift.pt")
fig.savefig(HERE / "shift_test.png", dpi=110)
plt.show()             # keep the window open until it is closed
