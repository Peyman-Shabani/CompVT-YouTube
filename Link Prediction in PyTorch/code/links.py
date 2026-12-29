import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- hide some links, so we can check our guesses later
def hide_links(A, share=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    pairs = A.triu(1).nonzero()                 # every link once
    pairs = pairs[torch.randperm(len(pairs), generator=g)]
    n = int(share * len(pairs))
    hidden, known = pairs[:n], pairs[n:]
    seen = torch.zeros_like(A)
    seen[known[:, 0], known[:, 1]] = 1
    return hidden, known, seen + seen.T

# ---- pairs without a link, picked at random
def strangers(A, n):
    pairs = torch.randint(0, len(A), (3 * n, 2))
    i, j = pairs.T
    return pairs[(A[i, j] == 0) & (i != j)][:n]

# ---- a graph network: a list of numbers for every node
class Encoder(nn.Module):
    def __init__(self, n_in, size=64):
        super().__init__()
        self.first = nn.Linear(n_in, size)
        self.second = nn.Linear(size, size)

    def forward(self, x, A):
        A = A + torch.eye(len(A))               # every node sees itself
        mean = A / A.sum(dim=1, keepdim=True)
        x = torch.relu(mean @ self.first(x))
        return mean @ self.second(F.dropout(x, 0.5, self.training))

# ---- the score of a pair: how well do the two lists match?
def score(z, pairs):
    return (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(dim=1)

# ---- one step of training: real links up, strangers down
def train_step(net, opt, x, seen, known):
    net.train()
    z = net(x, seen)
    yes = score(z, known)
    no = score(z, strangers(seen, len(known)))
    loss = -(F.logsigmoid(yes).mean() + F.logsigmoid(-no).mean())
    opt.zero_grad()
    loss.backward()
    opt.step()

# ---- the exam: is the hidden link ahead of the strangers?
def exam(yes, no):
    ahead = (yes[:, None] > no[None, :]).float()
    equal = (yes[:, None] == no[None, :]).float()
    return 100 * (ahead + 0.5 * equal).mean().item()
