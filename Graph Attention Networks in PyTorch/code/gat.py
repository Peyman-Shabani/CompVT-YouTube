import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- a plain layer: every neighbor counts the same
class MeanLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out, bias=False)

    def forward(self, x, A):
        weight = A / A.sum(dim=1, keepdim=True)
        return weight @ self.linear(x)

# ---- attention: the network decides how much each neighbor counts
class AttentionLayer(nn.Module):
    def __init__(self, n_in, n_out, dropout=0.0):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out, bias=False)
        self.listen = nn.Linear(n_out, 1, bias=False)
        self.speak = nn.Linear(n_out, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A):
        h = self.linear(x)                          # 1. transform
        score = self.listen(h) + self.speak(h).T    # 2. every pair
        score = F.leaky_relu(score, 0.2)
        score = score.masked_fill(A == 0, -1e9)     # 3. neighbors only
        self.weight = score.softmax(dim=1)          # 4. sum up to 1
        return self.dropout(self.weight) @ h        # 5. weighted average

# ---- several heads side by side, each one with its own attention
class MultiHead(nn.Module):
    def __init__(self, n_in, n_out, heads, dropout=0.0):
        super().__init__()
        self.heads = nn.ModuleList(
            AttentionLayer(n_in, n_out, dropout) for _ in range(heads))

    def forward(self, x, A):
        return torch.cat([head(x, A) for head in self.heads], dim=1)

# ---- two layers, with or without attention
class Network(nn.Module):
    def __init__(self, n_in, n_out, attention, dropout=0.6):
        super().__init__()
        if attention:
            self.first = MultiHead(n_in, 8, heads=8, dropout=dropout)
            self.second = AttentionLayer(64, n_out, dropout)
        else:
            self.first = MeanLayer(n_in, 64)
            self.second = MeanLayer(64, n_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A):
        x = F.elu(self.first(self.dropout(x), A))
        return self.second(self.dropout(x), A)
