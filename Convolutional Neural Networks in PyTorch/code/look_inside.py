import torch
import matplotlib.pyplot as plt
from live_style import *
from networks import *

net = conv_network()                            # run train_cnn.py first
net.load_state_dict(torch.load(HERE / "cnn_net.pt", map_location=device))
X_test, y_test = load(train=False)

fig, axes = plt.subplots(6, 9, figsize=(13, 8.5), layout="constrained")
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
for ax in axes[1:, 0]:
    ax.set_visible(False)                       # the first column is empty

with torch.no_grad():
    for k in range(20):                         # the first 20 test digits
        x = X_test[k:k + 1]
        first = net[:2](x)[0].cpu()             # 16 maps, 28 x 28
        second = net[:5](x)[0].cpu()            # 32 maps, 14 x 14
        guess = net(x).argmax().item()
        axes[0, 0].imshow(x[0, 0].cpu(), cmap="gray")
        for ax, m in zip(axes[:2, 1:].flat, first):
            ax.imshow(m, cmap=H_MAP)
        for ax, m in zip(axes[2:, 1:].flat, second):
            ax.imshow(m, cmap=H_MAP)
        fig.suptitle(f"answer: {guess}   (rows 1-2: first layer,"
                     f" rows 3-6: second layer)")
        refresh(fig, 1)

fig.savefig(HERE / "look_inside.png", dpi=110)
plt.show()             # keep the window open until it is closed
