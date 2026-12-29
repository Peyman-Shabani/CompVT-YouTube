import torch
import torch.nn.functional as F
from noise import STEPS, beta, left, add_noise

# ---- practice: guess the noise that was added
def practice(net, x, *label):
    t = torch.randint(0, STEPS, (len(x),), device=x.device)
    noise = torch.randn_like(x)
    guess = net(add_noise(x, t, noise), t, *label)
    return F.mse_loss(guess, noise)

# ---- create: start with pure noise and remove a little at every step
@torch.no_grad()
def create(net, shape, *label, device="cpu", show=None):
    x = torch.randn(shape, device=device)
    for t in reversed(range(STEPS)):
        guess = net(x, torch.full((shape[0],), t, device=device), *label)
        x = x - beta[t] / (1 - left[t]).sqrt() * guess
        x = x / (1 - beta[t]).sqrt()
        if t > 0:                               # a little fresh noise
            x = x + beta[t].sqrt() * torch.randn_like(x)
        if show:
            show(x, t)
    return x
