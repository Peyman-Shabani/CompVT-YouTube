import torch
import torch.nn as nn

class RNN(nn.Module):
    def __init__(self, inputs, memory):
        super().__init__()
        self.memory = memory
        self.new = nn.Linear(inputs, memory)
        self.old = nn.Linear(memory, memory)

    def forward(self, x, h=None):       # x: (batch, steps, inputs)
        if h is None:
            h = torch.zeros(len(x), self.memory)
        notes = []
        for t in range(x.shape[1]):     # one step after the other
            h = torch.tanh(self.new(x[:, t]) + self.old(h))
            notes.append(h)
        return torch.stack(notes, 1), h

if __name__ == "__main__":
    torch.manual_seed(0)
    net = RNN(inputs=2, memory=3)
    cat = torch.tensor([1.0, 0.0])
    mouse = torch.tensor([0.0, 1.0])
    for name, words in (("cat, mouse", [cat, mouse]), ("mouse, cat", [mouse, cat])):
        _, h = net(torch.stack(words)[None])
        print(name, "->", [round(v, 2) for v in h[0].tolist()])
