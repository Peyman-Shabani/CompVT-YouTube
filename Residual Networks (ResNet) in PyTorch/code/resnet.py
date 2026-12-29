import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, a, b, step, shortcut):
        super().__init__()
        self.shortcut = shortcut
        self.step, self.extra = step, b - a
        self.layers = nn.Sequential(
            nn.Conv2d(a, b, 3, step, padding=1, bias=False),
            nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b))

    def skip(self, x):                  # x itself, or x in a new size
        x = x[:, :, ::self.step, ::self.step]
        return nn.functional.pad(x, (0, 0, 0, 0, 0, self.extra))

    def forward(self, x):
        y = self.layers(x)
        if self.shortcut:
            y = y + self.skip(x)        # the whole idea is in this line
        return torch.relu(y)

# ---- 6 n + 2 layers, with or without shortcuts
def network(n, shortcut):
    blocks = []
    a = 16
    for b in (16, 32, 64):
        for k in range(n):
            step = 2 if k == 0 and b > 16 else 1
            blocks.append(Block(a, b, step, shortcut))
            a = b
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16),
        nn.ReLU(), *blocks,
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    return net

if __name__ == "__main__":
    x = torch.randn(2, 3, 32, 32)
    for n in (3, 9):
        net = network(n, shortcut=True)
        size = sum(p.numel() for p in net.parameters())
        print(f"{6 * n + 2} layers, {size:,} weights,", tuple(net(x).shape))
