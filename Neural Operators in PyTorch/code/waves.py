from pathlib import Path
import math
import torch
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
FINE, SPEED = 1024, 0.01                # points, and how fast waves fade

# ---- random smooth starting curves on a circle
def starts(n):
    k = torch.arange(1, 9)
    size = torch.randn(2, n, 8, dtype=torch.double) / k ** 1.0
    x = torch.arange(FINE, dtype=torch.double) / FINE * 2 * math.pi
    wave = torch.outer(k, x)
    return 0.6 * (size[0] @ wave.cos() + size[1] @ wave.sin())

# ---- the slow way: thousands of tiny steps of the Burgers equation
def solve(u, time=1.0, steps=2000, show=None):
    k = torch.fft.rfftfreq(u.shape[1], 1 / u.shape[1])
    keep = k < u.shape[1] / 3
    dt = time / steps
    fade = torch.exp(-SPEED * k ** 2 * dt)
    def push(v):                        # - u du/dx
        u = torch.fft.irfft(v, n=FINE)
        return -0.5j * k * torch.fft.rfft(u * u) * keep
    v = torch.fft.rfft(u)
    for step in range(steps):
        a = push(v)
        b = push((v + dt * a) * fade)
        v = (v + dt / 2 * a) * fade + dt / 2 * b
        if show and step % 40 == 0:
            show(torch.fft.irfft(v, n=FINE), (step + 1) * dt)
    return torch.fft.irfft(v, n=FINE)

if __name__ == "__main__":
    torch.manual_seed(0)
    u = starts(1200)
    x = torch.linspace(0, 1, FINE)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    def show(v, t):
        ax.clear()
        ax.plot(x, u[0], color=LAVENDER, lw=2, label="start")
        ax.plot(x, v[0], color=YELLOW, lw=3, label=f"time {t:.2f}")
        ax.set(ylim=(-3, 3), xlabel="place", ylabel="height")
        ax.legend()
        refresh(fig)
    v = solve(u, show=show)
    torch.save((u.float(), v.float()), HERE / "waves.pt")
    print("saved", tuple(u.shape), "largest value", round(v.abs().max().item(), 2))
    plt.show()         # keep the window open until it is closed
