import torch
import torch.nn as nn

# ---- a normal network, with dropout after every hidden layer
def make_net(n_in, n_out, size=100, drop=0.1):
    return nn.Sequential(
        nn.Linear(n_in, size), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(size, size), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(size, n_out))

# ---- way 1: ask the same network many times, with dropout still on
def ask_with_dropout(net, x, times=50):
    net.train()                             # train mode = dropout is on
    with torch.no_grad():
        return torch.stack([net(x) for _ in range(times)])

# ---- way 2: ask several networks, each one trained on its own
def ask_team(nets, x):
    with torch.no_grad():
        return torch.stack([net.eval()(x) for net in nets])
