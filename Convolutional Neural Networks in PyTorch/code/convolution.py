from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent

# ---- convolution: slide a small filter over a picture
def convolve(picture, filt):
    size = filt.shape[0]                        # 3 for a 3 x 3 filter
    rows = picture.shape[0] - size + 1
    cols = picture.shape[1] - size + 1
    out = torch.zeros(rows, cols)
    for r in range(rows):
        for c in range(cols):
            window = picture[r:r + size, c:c + size]
            out[r, c] = (window * filt).sum()
    return out

# ---- a tiny picture: dark on the left, bright on the right
picture = torch.tensor([[0., 0., 0., 1., 1., 1.]] * 6)
edge = torch.tensor([[-1., 0., 1.],
                     [-1., 0., 1.],
                     [-1., 0., 1.]])
print("tiny picture:")
print(convolve(picture, edge))

# ---- a real digit, compared with PyTorch
data = MNIST(root=HERE / "data", train=True, download=True)
digit = data.data[7].float() / 255              # a handwritten 3
mine = convolve(digit, edge)
torchs = F.conv2d(digit[None, None], edge[None, None])[0, 0]
print("picture", tuple(digit.shape), " result", tuple(mine.shape))
print(f"largest difference: {(mine - torchs).abs().max():.6f}")

# ---- live: the window slides, and the result fills in
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
axes[0].imshow(digit, cmap="gray")
box = plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, ec=YELLOW, lw=3)
axes[0].add_patch(box)
result = torch.zeros_like(mine)
image = axes[1].imshow(result, cmap=W_MAP, vmin=-3, vmax=3)
axes[0].set(title="the digit", xticks=[], yticks=[])
axes[1].set(title="the feature map", xticks=[], yticks=[])

for r in range(mine.shape[0]):
    for c in range(mine.shape[1]):
        result[r, c] = mine[r, c]
        if c % 5 == 0:                          # draw every fifth step
            box.set_xy((c - 0.5, r - 0.5))
            image.set_data(result)
            refresh(fig)

fig.savefig(HERE / "convolution.png", dpi=110)
plt.show()             # keep the window open until it is closed
