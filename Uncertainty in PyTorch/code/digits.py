from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
from unsure import *
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

def load(train):
    data = MNIST(HERE / "data", train=train, download=True)
    x = data.data.reshape(-1, 784).float() / 255
    return x.to(device), data.targets.to(device)

x, y = load(train=True)
x_new, y_new = load(train=False)

# ---- a team of 5 networks: same job, different random starts
team = []
for k in range(5):
    net = make_net(784, 10, size=200).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for step in range(2000):
        pick = torch.randint(0, len(x), (128,), device=device)
        loss = F.cross_entropy(net(x[pick]), y[pick])
        opt.zero_grad()
        loss.backward()
        opt.step()
    team.append(net)

# ---- the average of all opinions, and how sure the team is
def ask(pictures):
    chances = ask_team(team, pictures).softmax(dim=-1)
    sure, digit = chances.mean(dim=0).max(dim=-1)
    return chances, sure, digit

chances, sure, digit = ask(x_new)
right = digit == y_new
order = sure.argsort(descending=True)
print(f"all pictures: {100 * right.float().mean():.1f}% right")
for share in (0.95, 0.9, 0.8):
    keep = order[:int(share * len(order))]
    print(f"answer only the surest {100 * share:.0f}%: "
          f"{100 * right[keep].float().mean():.2f}% right")

# ---- turn a digit slowly: when does the team get unsure?
def turn(picture, angle):
    a = torch.tensor(angle * torch.pi / 180, device=device)
    spin = torch.stack([torch.stack([a.cos(), -a.sin(), 0 * a]),
                        torch.stack([a.sin(), a.cos(), 0 * a])])[None]
    place = F.affine_grid(spin, (1, 1, 28, 28), align_corners=False)
    return F.grid_sample(picture.view(1, 1, 28, 28), place,
                         align_corners=False).view(1, 784)

angles = list(range(0, 181, 15))
three = x_new[(y_new == 3).nonzero()[7, 0]]
fig, axes = plt.subplots(2, len(angles), figsize=(16, 4),
                         layout="constrained")
for ax, angle in zip(axes.T, angles):
    turned = turn(three, angle)
    chances, sure, digit = ask(turned)
    ax[0].imshow(turned.view(28, 28).cpu(), cmap="gray")
    ax[0].set(title=f"{digit.item()}? {100 * sure.item():.0f}%",
              xticks=[], yticks=[])
    ax[1].bar(range(10), chances[:, 0].mean(dim=0).cpu(), color=YELLOW)
    ax[1].set(ylim=(0, 1), xticks=[], yticks=[])
    print(angle, "degrees:", chances[:, 0].argmax(dim=-1).tolist(),
          f"{100 * sure.item():.0f}% sure")
    refresh(fig)
fig.savefig(HERE / "digits.png", dpi=110)
plt.show()             # keep the window open until it is closed
