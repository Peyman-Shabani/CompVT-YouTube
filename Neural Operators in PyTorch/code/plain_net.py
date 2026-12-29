import torch.nn as nn

# ---- a normal convolutional network, for comparison
class PlainNet(nn.Module):
    def __init__(self, width=64, layers=8):
        super().__init__()
        parts, a = [], 1
        for _ in range(layers):
            parts += [nn.Conv1d(a, width, 9, padding=4,
                                padding_mode="circular"), nn.GELU()]
            a = width
        self.net = nn.Sequential(*parts, nn.Conv1d(width, 1, 1))

    def forward(self, u):
        return self.net(u[:, None])[:, 0]
