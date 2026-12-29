import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, a, b, info):
        super().__init__()
        self.conv1 = nn.Conv2d(a, b, 3, padding=1)
        self.conv2 = nn.Conv2d(b, b, 3, padding=1)
        self.info = nn.Linear(info, b)
        self.norm1, self.norm2 = nn.GroupNorm(8, b), nn.GroupNorm(8, b)
        self.act = nn.SiLU()

    def forward(self, x, info):
        x = self.act(self.norm1(self.conv1(x)))
        x = x + self.info(info)[:, :, None, None]   # which step, which digit
        return self.act(self.norm2(self.conv2(x)))

# ---- down to see the whole digit, up again to draw the details
class UNet(nn.Module):
    def __init__(self, steps, labels=10, c=32, info=128):
        super().__init__()
        self.step = nn.Embedding(steps, info)
        self.label = nn.Embedding(labels, info)
        self.down1 = Block(1, c, info)
        self.down2 = Block(c, 2 * c, info)
        self.middle = Block(2 * c, 2 * c, info)
        self.up2 = Block(4 * c, c, info)
        self.up1 = Block(2 * c, c, info)
        self.small = nn.MaxPool2d(2)
        self.big = nn.Upsample(scale_factor=2)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x, t, label):
        info = self.step(t) + self.label(label)
        a = self.down1(x, info)                     # 28 x 28
        b = self.down2(self.small(a), info)         # 14 x 14
        m = self.middle(self.small(b), info)        #  7 x 7
        y = self.up2(torch.cat([self.big(m), b], dim=1), info)
        y = self.up1(torch.cat([self.big(y), a], dim=1), info)
        return self.out(y)
