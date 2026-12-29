import math
import torch
import torch.nn as nn

# ---- every word asks, every word answers
class SelfAttention(nn.Module):
    def __init__(self, width, size):
        super().__init__()
        self.query = nn.Linear(width, size, bias=False)
        self.key = nn.Linear(width, size, bias=False)
        self.value = nn.Linear(width, size, bias=False)

    def forward(self, x):                       # batch, words, width
        q, k, v = self.query(x), self.key(x), self.value(x)
        score = q @ k.transpose(1, 2)           # every pair of words
        score = score / math.sqrt(k.shape[2])   # keep the scores small
        n = x.shape[1]
        future = torch.ones(n, n, device=x.device).triu(1).bool()
        score = score.masked_fill(future, -1e9)     # no peeking ahead
        self.weight = score.softmax(dim=2)      # each row sums to 1
        return self.weight @ v                  # a weighted average

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1, 5, 16)                   # 5 words, 16 numbers each
    layer = SelfAttention(16, 8)
    print("in ", tuple(x.shape), "  out", tuple(layer(x).shape))
    print(layer.weight[0].detach().numpy().round(2))
