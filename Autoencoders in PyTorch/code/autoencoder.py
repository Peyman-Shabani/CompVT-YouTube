from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- handwritten digits: 784 pixels each, from 0 (dark) to 1 (bright)
def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    return d.data.float().view(-1, 784).to(device) / 255, d.targets

# ---- squeeze the picture into a few numbers, then draw it again
class Autoencoder(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, code))                # the bottleneck
        self.decoder = nn.Sequential(
            nn.Linear(code, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 784), nn.Sigmoid())  # pixels from 0 to 1

    def forward(self, x):
        return self.decoder(self.encoder(x))
