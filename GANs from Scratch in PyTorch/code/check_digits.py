from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
if not (HERE / "generator.pt").exists():
    raise SystemExit("generator.pt not found: run gan_digits.py first")

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)

torch.manual_seed(1)

# the same 10,000 training digits, prepared exactly as in gan_digits.py
mnist = MNIST(root=HERE / "data", train=True, download=True)
x = mnist.data[:10000].float().unsqueeze(1) / 255
X = F.interpolate(x, size=(16, 16), mode="area").view(-1, 256) * 2 - 1
X = X.to(device)
y = mnist.targets[:10000]

# the trained generator
G = nn.Sequential(
    nn.Linear(32, 256), nn.ReLU(),
    nn.Linear(256, 256), nn.ReLU(),
    nn.Linear(256, 256), nn.Tanh())
G.load_state_dict(torch.load(HERE / "generator.pt", map_location=device))
with torch.no_grad():
    fakes = G(torch.randn(500, 32))

# 1) copies? distance from each image to its nearest training digit
near = torch.cdist(fakes, X).min(dim=1)    # distance, and which digit
d_fake = near.values
# for comparison: real digits vs the other training digits
d_real = torch.cdist(X[:500], X[500:]).min(dim=1).values
print(f"nearest training digit, median distance:  "
      f"fakes {d_fake.median():.2f}   real {d_real.median():.2f}")

# the plots and the classifier run on the CPU
X, fakes, nearest = X.cpu(), fakes.cpu(), near.indices.cpu()
d_fake, d_real = d_fake.cpu(), d_real.cpu()

# ---- live window 1: each fake next to its nearest training digit
def show(ax, image, cmap):
    ax.imshow(image.view(16, 16).numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set(xticks=[], yticks=[])

fig1 = plt.figure(figsize=(14, 7), layout="constrained")
fig1.suptitle("1) Are the fakes copies of training digits?",
              fontsize=17, weight="bold")
left, right = fig1.subfigures(1, 2, width_ratios=[1, 1.5])
pair_axes = left.subplots(4, 2)
ax = right.subplots()
bins = np.linspace(0, 9, 46)
for i in range(0, 500, 10):                   # 10 more fakes at every update
    if not plt.fignum_exists(fig1.number):
        break
    row = (i // 10) % 4                       # replace one of the 4 pairs
    for a in pair_axes[row]:
        a.clear()
    show(pair_axes[row, 0], fakes[i], FAKE_MAP)
    show(pair_axes[row, 1], X[nearest[i]], REAL_MAP)
    pair_axes[row, 1].set_ylabel(f"distance\n{d_fake[i]:.2f}", rotation=0,
                                 labelpad=34, color=WHITE)
    pair_axes[0, 0].set_title("fake", color=YELLOW)
    pair_axes[0, 1].set_title("nearest real digit")

    n = i + 10
    ax.clear()
    ax.hist(d_real[:n].numpy(), bins, color=WHITE, alpha=0.45,
            label="real digits")
    ax.hist(d_fake[:n].numpy(), bins, color=YELLOW, alpha=0.65, label="fakes")
    ax.axvline(d_real[:n].median(), color=WHITE, lw=2, ls="--")
    ax.axvline(d_fake[:n].median(), color=YELLOW, lw=2, ls="--")
    ax.set(xlim=(0, 9), ylim=(0, 75),
           xlabel="distance to the nearest training digit (0 = exact copy)",
           ylabel="number of images")
    ax.set_title(f"{n} images each.  median:  fakes {d_fake[:n].median():.2f}"
                 f"   real {d_real[:n].median():.2f}")
    ax.legend(loc="upper left")
    refresh(fig1, 0.05)
fig1.savefig(HERE / "check_copies.png", dpi=110)

# 2) all ten digits? ask a classifier trained on 5,000 real digits
print("training the classifier (takes a little while) ...")
clf = SVC(C=10, probability=True, random_state=0)
clf.fit(X[:5000].numpy(), y[:5000].numpy())
prob = clf.predict_proba(fakes.numpy())
labels = prob.argmax(axis=1)
print("how many of each digit:", np.bincount(labels, minlength=10).tolist())
conf = prob.max(axis=1)              # the classifier's confidence per fake
print(f"classifier confidence, median:  fakes {np.median(conf):.2f}")

# ---- live window 2: sort the fakes into ten columns, one column per label
ROWS = 8                                    # the latest 8 fakes of each digit
wall = np.full((ROWS * 17, 10 * 17), -1.0)  # one picture of 8 x 10 tiles
counts = np.zeros(10, int)

fig2, (ax_wall, ax_bar) = plt.subplots(2, 1, figsize=(10, 10),
                                       layout="constrained",
                                       height_ratios=[2.6, 1])
wall_image = ax_wall.imshow(wall, cmap=FAKE_MAP, vmin=-1, vmax=1)
ax_wall.set(xticks=np.arange(10) * 17 + 8, xticklabels=range(10), yticks=[])
ax_wall.tick_params(axis="x", top=True, labeltop=True, bottom=False,
                    labelbottom=False, labelsize=16, labelcolor=LAVENDER)
ax_wall.set_xlabel("the latest fakes the classifier put in each column")
bars = ax_bar.bar(range(10), counts, color=YELLOW)
numbers = [ax_bar.text(d, 0, "0", ha="center", va="bottom")
           for d in range(10)]
ax_bar.set(xticks=range(10), ylim=(0, 1.2 * np.bincount(labels).max()),
           ylabel="how many fakes")
for i, d in enumerate(labels):
    r, c = (counts[d] % ROWS) * 17, d * 17
    wall[r:r + 16, c:c + 16] = fakes[i].view(16, 16).numpy()
    counts[d] += 1
    if (i + 1) % 5 == 0:                      # 5 more fakes at every update
        wall_image.set_data(wall)
        for bar, number, k in zip(bars, numbers, counts):
            bar.set_height(k)
            number.set(y=k, text=str(k))
        fig2.suptitle(f"2) Are all ten digits there?   {i + 1} fakes sorted,"
                      f"   median confidence {np.median(conf[:i + 1]):.0%}",
                      fontsize=15, weight="bold")
        refresh(fig2, 0.03)
fig2.savefig(HERE / "check_classes.png", dpi=110)
plt.show()             # keep the windows open until they are closed
