from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pictures import make_pictures, NAMES
from unet import UNet
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
x, answer = make_pictures(2000, seed=0)             # to learn from
x_new, answer_new = make_pictures(200, seed=1)      # the exam
x, answer = x.to(device), answer.to(device)
x_new, answer_new = x_new.to(device), answer_new.to(device)

# ---- how well do two areas overlap? shared part / everything together
def overlap(guess, answer):
    scores = []
    for c in range(1, len(NAMES)):
        shared = ((guess == c) & (answer == c)).sum()
        together = ((guess == c) | (answer == c)).sum()
        scores.append(100 * shared / together)
    return torch.stack(scores).mean().item()

nets = {"without bridges": UNet(4, bridges=False).to(device),
        "U-Net": UNet(4).to(device)}
opts = {name: torch.optim.Adam(net.parameters(), lr=0.002)
        for name, net in nets.items()}
plans = {name: torch.optim.lr_scheduler.OneCycleLR(opt, 0.004, 601)
         for name, opt in opts.items()}          # big steps, then small ones

# ---- live: one new picture, and the guess for every pixel
colors = ListedColormap([PANEL, YELLOW, LAVENDER, WHITE])
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
guesses = {}
for step in range(601):
    pick = torch.randint(0, len(x), (32,), device=device)
    for name, net in nets.items():
        net.train()
        loss = F.cross_entropy(net(x[pick]), answer[pick])
        opts[name].zero_grad()
        loss.backward()
        opts[name].step()
        plans[name].step()
    if step % 20 == 0:
        for name, net in nets.items():
            net.eval()
            with torch.no_grad():
                guesses[name] = net(x_new).argmax(dim=1)
        shown = [("picture", x_new[0].permute(1, 2, 0))] + [
            (name, guess[0]) for name, guess in guesses.items()] + [
            ("right answer", answer_new[0])]
        for ax, (name, picture) in zip(axes, shown):
            ax.clear()
            ax.imshow(picture.cpu(), cmap=colors, vmin=0, vmax=3)
            ax.set(title=name, xticks=[], yticks=[])
        fig.suptitle(f"step {step}")
        refresh(fig)

for name, guess in guesses.items():
    right = 100 * (guess == answer_new).float().mean().item()
    print(f"{name:16s} pixels right {right:.1f}%   "
          f"overlap {overlap(guess, answer_new):.1f}%")
nothing = 100 * (answer_new == 0).float().mean().item()
print(f"always 'background': pixels right {nothing:.1f}%")
fig.savefig(HERE / "shapes.png", dpi=110)
plt.show()             # keep the window open until it is closed
