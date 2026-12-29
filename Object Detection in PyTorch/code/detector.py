import torch
import torch.nn as nn
import torch.nn.functional as F
from scenes import SIZE, CELL, CELLS

def layer(n_in, n_out, shrink=False):
    return nn.Sequential(nn.Conv2d(n_in, n_out, 3, padding=1),
                         nn.BatchNorm2d(n_out), nn.ReLU(),
                         nn.MaxPool2d(2) if shrink else nn.Identity())

# ---- 15 numbers per cell: 1 "is it here?" + 4 for the box + 10 digits
class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            layer(1, 32, shrink=True), layer(32, 64, shrink=True),
            layer(64, 128, shrink=True), layer(128, 128), layer(128, 128),
            nn.AdaptiveAvgPool2d(CELLS), layer(128, 128),
            nn.Conv2d(128, 15, 1))

    def forward(self, pages):
        out = self.net(pages)
        return out[:, 0], out[:, 1:5].sigmoid(), out[:, 5:]

# ---- three questions, three mistakes
def loss_fn(guess, answer):
    there, box, kind = guess
    is_there, right_box, right_kind = answer
    has = is_there == 1
    where = F.binary_cross_entropy_with_logits(there, is_there)
    shape = F.l1_loss(box.permute(0, 2, 3, 1)[has],
                      right_box.permute(0, 2, 3, 1)[has])
    what = F.cross_entropy(kind.permute(0, 2, 3, 1)[has], right_kind[has])
    return 10 * where + 5 * shape + what

# ---- how well do two boxes match? shared area / total area
def iou(a, b):
    x0, y0 = torch.maximum(a[..., 0], b[..., 0]), torch.maximum(a[..., 1], b[..., 1])
    x1, y1 = torch.minimum(a[..., 2], b[..., 2]), torch.minimum(a[..., 3], b[..., 3])
    shared = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    area = lambda c: (c[..., 2] - c[..., 0]) * (c[..., 3] - c[..., 1])
    return shared / (area(a) + area(b) - shared)

# ---- from the numbers of one page to a short list of boxes
def read_boxes(there, box, kind, sure=0.5, same=0.3):
    row, col = (there.sigmoid() > sure).nonzero().T
    score = there.sigmoid()[row, col]
    cx, cy, w, h = box[:, row, col]
    cx, cy = (cx + col) * CELL, (cy + row) * CELL
    w, h = w * SIZE, h * SIZE
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    digit = kind[:, row, col].argmax(dim=0)
    keep, todo = [], score.argsort(descending=True).tolist()
    while todo:                                 # the surest box first
        best = todo.pop(0)
        keep.append(best)
        todo = [k for k in todo if iou(boxes[best], boxes[k]) < same]
    return boxes[keep], digit[keep], score[keep]
