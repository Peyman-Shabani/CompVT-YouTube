import torch
import torch.nn as nn

# ---- how many steps is it from every node to every other node?
def distances(A, longest=20):
    n = len(A)
    dist = torch.full((n, n), longest)
    reached = torch.eye(n, dtype=torch.bool)
    for steps in range(longest):
        dist[reached & (dist == longest)] = steps
        reached = (reached.float() @ (A + torch.eye(n))) > 0
    return dist

# ---- attention between all nodes, with a bonus for the distance
class GraphAttention(nn.Module):
    def __init__(self, size, heads=4, longest=20, use_map=True):
        super().__init__()
        self.heads, self.use_map = heads, use_map
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size)
        self.value = nn.Linear(size, size)
        self.bonus = nn.Embedding(longest + 1, heads)
        nn.init.zeros_(self.bonus.weight)
        self.out = nn.Linear(size, size)

    def forward(self, x, dist):
        b, n, size = x.shape
        split = lambda h: h.view(b, n, self.heads, -1).transpose(1, 2)
        q = split(self.query(x))
        k = split(self.key(x))
        v = split(self.value(x))
        score = q @ k.transpose(2, 3) / q.shape[-1] ** 0.5
        if self.use_map:
            score = score + self.bonus(dist).permute(2, 0, 1)
        self.weight = score.softmax(dim=-1)
        x = (self.weight @ v).transpose(1, 2).reshape(b, n, size)
        return self.out(x)

# ---- one block: listen to the others, then think
class Block(nn.Module):
    def __init__(self, size, heads=4, use_map=True):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(size), nn.LayerNorm(size)
        self.attention = GraphAttention(size, heads, use_map=use_map)
        self.think = nn.Sequential(
            nn.Linear(size, 2 * size), nn.GELU(), nn.Linear(2 * size, size))

    def forward(self, x, dist):
        x = x + self.attention(self.norm1(x), dist)
        return x + self.think(self.norm2(x))

class GraphTransformer(nn.Module):
    def __init__(self, n_in, n_out, size=32, layers=1, use_map=True):
        super().__init__()
        self.start = nn.Linear(n_in, size)
        self.blocks = nn.ModuleList(
            Block(size, use_map=use_map) for _ in range(layers))
        self.answer = nn.Linear(size, n_out)

    def forward(self, x, dist):
        x = self.start(x)
        for block in self.blocks:
            x = block(x, dist)
        return self.answer(x)

# ---- for comparison: a graph network that only asks its neighbors
class NeighborNetwork(nn.Module):
    def __init__(self, n_in, n_out, size=32, layers=2):
        super().__init__()
        self.start = nn.Linear(n_in, size)
        self.own = nn.ModuleList(
            nn.Linear(size, size) for _ in range(layers))
        self.near = nn.ModuleList(
            nn.Linear(size, size) for _ in range(layers))
        self.answer = nn.Linear(size, n_out)

    def forward(self, x, A):
        mean = A / A.sum(dim=1, keepdim=True)
        x = self.start(x)
        for own, near in zip(self.own, self.near):
            x = x + torch.relu(own(x) + near(mean @ x))
        return self.answer(x)
