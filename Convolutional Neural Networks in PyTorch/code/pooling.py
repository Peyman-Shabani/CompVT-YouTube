from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent

# ---- max pooling: keep the largest value of every 2 x 2 block
def max_pool(x):
    rows, cols = x.shape[0] // 2, x.shape[1] // 2
    out = torch.zeros(rows, cols)
    for r in range(rows):
        for c in range(cols):
            block = x[2 * r:2 * r + 2, 2 * c:2 * c + 2]
            out[r, c] = block.max()
    return out

# ---- a small example
x = torch.tensor([[1., 3., 0., 0.],
                  [0., 2., 0., 1.],
                  [0., 0., 5., 2.],
                  [4., 0., 1., 0.]])
print(max_pool(x))
same = torch.equal(max_pool(x), F.max_pool2d(x[None], 2)[0])
print("same as PyTorch:", same)

# ---- a real digit: filter, ReLU, then pooling
data = MNIST(root=HERE / "data", train=True, download=True)
digit = data.data[7].float() / 255
edge = torch.tensor([[-1., 0., 1.]] * 3)
found = F.conv2d(digit[None, None], edge[None, None], padding=1)[0, 0]
found = F.relu(found)                           # negative values become 0
small = max_pool(found)
print("before", tuple(found.shape), " after", tuple(small.shape))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
names = ["the digit", "after the filter and ReLU", "after pooling"]
for ax, picture, name in zip(axes, [digit, found, small], names):
    ax.imshow(picture, cmap="gray" if picture is digit else H_MAP)
    ax.set(title=name, xticks=[], yticks=[])
fig.savefig(HERE / "pooling.png", dpi=110)
plt.show()             # keep the window open until it is closed
