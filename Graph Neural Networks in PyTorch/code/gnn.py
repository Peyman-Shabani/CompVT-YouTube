import tarfile
import urllib.request
from pathlib import Path
import torch
import torch.nn as nn

# ---- the mean over each node's neighbours and itself, as one matrix
def mean_matrix(edges, n):
    A = torch.eye(n)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A / A.sum(dim=1, keepdim=True)       # each row sums to 1

class GraphLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)

    def forward(self, x, P):
        return P @ self.linear(x)        # same weights, then the mean

class GNN(nn.Module):
    def __init__(self, sizes, dropout=0.0):
        super().__init__()
        pairs = zip(sizes, sizes[1:])
        self.layers = nn.ModuleList(GraphLayer(a, b) for a, b in pairs)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, P):
        for k, layer in enumerate(self.layers):
            x = layer(self.dropout(x), P)
            if k < len(self.layers) - 1:
                x = torch.relu(x)
        return x

# ---- Cora: 2,708 papers, the words in each, and who cites whom
URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"

def load_cora(folder):
    folder = Path(folder)
    if not (folder / "cora" / "cora.content").exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, folder / "cora.tgz")
        with tarfile.open(folder / "cora.tgz") as f:
            f.extractall(folder, filter="data")
    rows = [r.split("\t") for r in open(folder / "cora" / "cora.content")]
    ids = {r[0]: k for k, r in enumerate(rows)}
    topics = sorted({r[-1].strip() for r in rows})
    words = torch.tensor([[float(v) for v in r[1:-1]] for r in rows])
    labels = torch.tensor([topics.index(r[-1].strip()) for r in rows])
    cites = [r.split() for r in open(folder / "cora" / "cora.cites")]
    links = [(ids[a], ids[b]) for a, b in cites]
    return words, labels, links, topics
