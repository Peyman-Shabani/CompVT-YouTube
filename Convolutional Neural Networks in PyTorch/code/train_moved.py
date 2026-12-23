import torch
import torch.nn as nn
from networks import *

X, y = load(train=True)
X_test, y_test = load(train=False)

def move(X, down, right):                       # the digits have empty borders
    return torch.roll(X, (down, right), dims=(-2, -1))

torch.manual_seed(0)
net = conv_network()
opt = torch.optim.Adam(net.parameters(), lr=0.001)
for step in range(5000):
    i = torch.randint(0, 50000, (64,), device=device)
    down, right = torch.randint(-4, 5, (2,)).tolist()   # a new place
    loss = nn.functional.cross_entropy(net(move(X[i], down, right)), y[i])
    opt.zero_grad()
    loss.backward()
    opt.step()

for pixels in range(5):
    print(f"moved by {pixels} pixels:"
          f" {mistakes(net, move(X_test, 0, pixels), y_test)} mistakes")
