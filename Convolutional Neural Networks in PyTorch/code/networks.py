from pathlib import Path
import torch
import torch.nn as nn
from torchvision.datasets import MNIST

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data: every digit is 1 channel, 28 rows, 28 columns
def load(train):
    d = MNIST(root=HERE / "data", train=train, download=True)
    X = d.data.float().view(-1, 1, 28, 28) / 255
    return X.to(device), d.targets.to(device)

# ---- a plain network: every pixel has its own weights
def plain_network():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128), nn.ReLU(),
        nn.Linear(128, 10)).to(device)

# ---- a convolutional neural network
def conv_network():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 10)).to(device)

@torch.no_grad()
def mistakes(net, X, y):
    net.eval()
    return (net(X).argmax(dim=1) != y).sum().item()

def count_weights(net):
    return sum(p.numel() for p in net.parameters())

if __name__ == "__main__":
    x = torch.zeros(1, 1, 28, 28, device=device)    # one empty picture
    print("start    ", tuple(x.shape))
    for layer in conv_network():
        x = layer(x)
        print(f"{type(layer).__name__:9s}", tuple(x.shape),
              f" weights: {count_weights(layer):,}")
    print(f"plain network          {count_weights(plain_network()):,}")
    print(f"convolutional network  {count_weights(conv_network()):,}")
