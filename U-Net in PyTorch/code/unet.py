import torch
import torch.nn as nn

# ---- two small convolutions, one after the other
def block(n_in, n_out):
    return nn.Sequential(
        nn.Conv2d(n_in, n_out, 3, padding=1), nn.BatchNorm2d(n_out),
        nn.ReLU(),
        nn.Conv2d(n_out, n_out, 3, padding=1), nn.BatchNorm2d(n_out),
        nn.ReLU())

class UNet(nn.Module):
    def __init__(self, classes, size=16, bridges=True):
        super().__init__()
        self.bridges = bridges
        # the way down: smaller pictures, more channels
        self.down1 = block(3, size)
        self.down2 = block(size, 2 * size)
        self.down3 = block(2 * size, 4 * size)
        self.bottom = block(4 * size, 8 * size)
        self.shrink = nn.MaxPool2d(2)
        # the way up: bigger pictures, fewer channels
        self.grow3 = nn.ConvTranspose2d(8 * size, 4 * size, 2, stride=2)
        self.up3 = block(8 * size, 4 * size)
        self.grow2 = nn.ConvTranspose2d(4 * size, 2 * size, 2, stride=2)
        self.up2 = block(4 * size, 2 * size)
        self.grow1 = nn.ConvTranspose2d(2 * size, size, 2, stride=2)
        self.up1 = block(2 * size, size)
        self.answer = nn.Conv2d(size, classes, 1)

    def join(self, x, saved):
        if not self.bridges:                    # for our experiment
            saved = torch.zeros_like(saved)
        return torch.cat([x, saved], dim=1)

    def forward(self, x):
        a = self.down1(x)                       # 64 x 64
        b = self.down2(self.shrink(a))          # 32 x 32
        c = self.down3(self.shrink(b))          # 16 x 16
        x = self.bottom(self.shrink(c))         #  8 x 8
        x = self.up3(self.join(self.grow3(x), c))
        x = self.up2(self.join(self.grow2(x), b))
        x = self.up1(self.join(self.grow1(x), a))
        return self.answer(x)                   # one score per class
