import torch
import torch.nn as nn

# ---- split the curve into waves, change the slow ones, add them up again
class WaveLayer(nn.Module):
    def __init__(self, width, waves):
        super().__init__()
        self.waves = waves
        self.weight = nn.Parameter(
            torch.randn(width, width, waves, 2) / width)

    def forward(self, x):                       # batch, width, points
        f = torch.fft.rfft(x, norm="forward")
        w = torch.view_as_complex(self.weight)
        out = torch.zeros_like(f)
        k = self.waves
        out[:, :, :k] = torch.einsum("bik,iok->bok", f[:, :, :k], w)
        out[:, :, 0] = out[:, :, 0].real            # wave 0 is just flat
        return torch.fft.irfft(out, n=x.shape[2], norm="forward")

class NeuralOperator(nn.Module):
    def __init__(self, width=48, waves=16, layers=4):
        super().__init__()
        self.start = nn.Conv1d(2, width, 1)         # height and place
        self.wave = nn.ModuleList(
            WaveLayer(width, waves) for _ in range(layers))
        self.point = nn.ModuleList(
            nn.Conv1d(width, width, 1) for _ in range(layers))
        self.end = nn.Sequential(
            nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1))

    def forward(self, u):                           # batch, points
        n = u.shape[1]
        place = torch.arange(n, device=u.device) / n
        x = torch.stack([u, place.expand_as(u)], dim=1)
        x = self.start(x)
        for wave, point in zip(self.wave, self.point):
            x = torch.nn.functional.gelu(wave(x) + point(x))
        return self.end(x)[:, 0]
