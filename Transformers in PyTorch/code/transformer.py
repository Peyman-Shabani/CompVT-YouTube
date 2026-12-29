import torch
import torch.nn as nn
from attention import SelfAttention

class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            SelfAttention(width, width // heads) for _ in range(heads))
        self.mix = nn.Linear(width, width)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width))
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.norm1(x)
        y = torch.cat([head(y) for head in self.heads], dim=2)
        x = x + self.dropout(self.mix(y))       # 1. listen to the others
        y = self.think(self.norm2(x))
        return x + self.dropout(y)              # 2. think alone

class Transformer(nn.Module):
    def __init__(self, letters, length, width=128, heads=4, blocks=4,
                 dropout=0.2):
        super().__init__()
        self.length = length
        self.letter = nn.Embedding(letters, width)      # what is it?
        self.place = nn.Embedding(length, width)        # where is it?
        self.blocks = nn.Sequential(
            *[Block(width, heads, dropout) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, letters)    # a score for every letter

    def forward(self, i):
        place = torch.arange(i.shape[1], device=i.device)
        x = self.letter(i) + self.place(place)
        return self.out(self.norm(self.blocks(x)))

    @torch.no_grad()
    def write(self, i, count, temperature=0.7):
        self.eval()
        for _ in range(count):
            score = self(i[:, -self.length:])[:, -1]    # the last place
            p = (score / temperature).softmax(dim=1)
            i = torch.cat([i, torch.multinomial(p, 1)], dim=1)
        self.train()
        return i
