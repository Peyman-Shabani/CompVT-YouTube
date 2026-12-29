from pathlib import Path
import torch
from torchvision.datasets import MNIST

SIZE, CELL = 96, 12             # 96 x 96 pixels, 8 x 8 cells
CELLS = SIZE // CELL

def load_digits(train):
    data = MNIST(Path(__file__).parent / "data", train=train, download=True)
    return data.data.float() / 255, data.targets

# ---- a page with a few digits of different sizes, and their boxes
def make_pages(digits, labels, n, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda k=1: torch.rand(k, generator=g)
    pages, objects = torch.zeros(n, 1, SIZE, SIZE), []
    for i in range(n):
        found = []
        for _ in range(int(1 + 4 * r())):               # 1 to 4 digits
            k = int(len(digits) * r())
            s = int(20 + 25 * r())                      # how big?
            digit = torch.nn.functional.interpolate(
                digits[k][None, None], size=(s, s), mode="bilinear")[0, 0]
            for _ in range(20):                         # look for a free place
                x0, y0 = ((SIZE - s) * r(2)).long().tolist()
                place = pages[i, 0, y0:y0 + s, x0:x0 + s]
                if ((place > 0.2) & (digit > 0.2)).sum() == 0:
                    place += digit
                    ys, xs = (digit > 0.2).nonzero().T
                    found.append([x0 + xs.min().item(), y0 + ys.min().item(),
                                  x0 + xs.max().item() + 1,
                                  y0 + ys.max().item() + 1,
                                  labels[k].item()])
                    break
        objects.append(torch.tensor(found).float())
    pages += 0.15 * torch.rand(pages.shape, generator=g)
    return pages.clamp(0, 1), objects           # x0, y0, x1, y1, digit

# ---- the right answer for every cell of the grid
def make_answer(objects):
    n = len(objects)
    there = torch.zeros(n, CELLS, CELLS)
    box = torch.zeros(n, 4, CELLS, CELLS)
    kind = torch.zeros(n, CELLS, CELLS).long()
    for i, found in enumerate(objects):
        for x0, y0, x1, y1, digit in found.tolist():
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2       # the middle
            col, row = int(cx // CELL), int(cy // CELL)
            there[i, row, col] = 1
            box[i, :, row, col] = torch.tensor(
                [cx / CELL - col, cy / CELL - row,
                 (x1 - x0) / SIZE, (y1 - y0) / SIZE])
            kind[i, row, col] = int(digit)
    return there, box, kind
