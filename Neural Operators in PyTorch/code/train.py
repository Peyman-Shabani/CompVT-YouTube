from pathlib import Path
import torch
import matplotlib.pyplot as plt
from operator_net import NeuralOperator
from plain_net import PlainNet
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, POINTS = 300, 50, 64

def error(guess, right):                # how far off, in percent
    return 100 * ((guess - right).norm(dim=1) / right.norm(dim=1)).mean()

def points(curves, n):                  # look at only n points
    return curves[:, ::curves.shape[1] // n]

if __name__ == "__main__":
    u, v = torch.load(HERE / "waves.pt")
    u, v = u.to(device), v.to(device)
    X, Y = points(u[:1000], POINTS), points(v[:1000], POINTS)
    torch.manual_seed(0)
    nets = {"neural operator": NeuralOperator(), "plain network": PlainNet()}
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for name, net in nets.items():
        net.to(device)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        for epoch in range(EPOCHS):
            for i in torch.randperm(1000, device=device).split(BATCH):
                loss = error(net(X[i]), Y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            plan.step()
            if epoch % 10 == 0:
                with torch.no_grad():
                    guess = net(points(u[1000:], POINTS))
                ax.clear()
                ax.plot(points(v[1000:], POINTS)[0].cpu(), color=WHITE,
                        lw=5, alpha=0.4, label="right answer")
                ax.plot(guess[0].cpu(), color=YELLOW, lw=3, label=name)
                ax.set(title=f"epoch {epoch}", ylim=(-2, 2))
                ax.legend()
                refresh(fig)
        print(name)
        for n in (64, 128, 256, 512, 1024):     # the exam: 200 new curves
            with torch.no_grad():
                e = error(net(points(u[1000:], n)), points(v[1000:], n))
            print(f"   {n:4} points: {e:5.1f}% off")
        torch.save(net.state_dict(), HERE / f"{name}.pt")
    plt.show()         # keep the window open until it is closed
