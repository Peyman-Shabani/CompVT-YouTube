from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformer import Transformer
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
STEPS, BATCH, LENGTH = 4000, 64, 96

# ---- the text: what was said in the videos of this channel
text = open(HERE / "text.txt", encoding="utf-8").read()
letters = sorted(set(text))
number = {c: k for k, c in enumerate(letters)}
data = torch.tensor([number[c] for c in text], device=device)
cut = int(0.9 * len(data))
train, test = data[:cut], data[cut:]            # keep 10% for the exam

def batch(d):
    start = torch.randint(0, len(d) - LENGTH - 1, (BATCH,))
    x = torch.stack([d[s:s + LENGTH] for s in start])
    y = torch.stack([d[s + 1:s + LENGTH + 1] for s in start])
    return x, y                                 # y = the next letters

@torch.no_grad()
def exam(net, d):
    net.eval()
    right = [(net(x).argmax(dim=2) == y).float().mean().item()
             for x, y in (batch(d) for _ in range(20))]
    net.train()
    return 100 * sum(right) / len(right)

def speak(net, start="so ", count=150):
    i = torch.tensor([[number[c] for c in start]], device=device)
    return "".join(letters[k] for k in net.write(i, count)[0].tolist())

if __name__ == "__main__":
    torch.manual_seed(0)
    net = Transformer(len(letters), LENGTH).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    print(f"{len(text):,} letters,",
          f"{sum(p.numel() for p in net.parameters()):,} weights")
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    steps, score = [], []
    for step in range(STEPS + 1):
        if step % 250 == 0:
            steps.append(step)
            score.append(exam(net, test))
            sample = speak(net)
            print(f"\nstep {step}   {score[-1]:.0f}% right\n{sample}")
            ax.clear()
            ax.plot(steps, score, "o-", color=YELLOW, lw=3)
            ax.set(xlim=(0, STEPS), ylim=(0, 100), xlabel="training step",
                   ylabel="% of next letters right", title=sample[:80])
            refresh(fig)
        x, y = batch(train)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), HERE / "transformer.pt")
    fig.savefig(HERE / "train_text.png", dpi=110)
    plt.show()         # keep the window open until it is closed
