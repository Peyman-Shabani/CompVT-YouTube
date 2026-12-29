import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, inputs, memory):
        super().__init__()
        self.memory = memory
        both = inputs + memory
        self.keep = nn.Linear(both, memory)
        self.write = nn.Linear(both, memory)
        self.show = nn.Linear(both, memory)
        self.idea = nn.Linear(both, memory)
        nn.init.ones_(self.keep.bias)           # start by keeping things

    def forward(self, x):               # x: (batch, steps, inputs)
        h = c = torch.zeros(len(x), self.memory)
        notes = []
        for t in range(x.shape[1]):
            z = torch.cat([x[:, t], h], 1)
            keep = torch.sigmoid(self.keep(z))      # 0 = erase, 1 = keep
            write = torch.sigmoid(self.write(z))    # 0 = skip,  1 = write
            show = torch.sigmoid(self.show(z))      # 0 = hide,  1 = show
            c = keep * c + write * torch.tanh(self.idea(z))
            h = show * torch.tanh(c)
            notes.append(h)
        return torch.stack(notes, 1), h
