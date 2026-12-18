import torch
from gnn import mean_matrix

# ---- a tiny graph: A-B, A-C, C-D
names = ["A", "B", "C", "D"]
edges = [(0, 1), (0, 2), (2, 3)]
x = torch.tensor([[1.0], [3.0], [5.0], [9.0]])  # one number per node

P = mean_matrix(edges, 4)
print(P)

# ---- one layer: the mean, then the same small update at every node
mean = P @ x
w, b = 2.0, -5.0
new = torch.relu(w * mean + b)

for name, m, v in zip(names, mean, new):
    print(f"{name}:  mean {m.item():.0f}   new value {v.item():.0f}")
