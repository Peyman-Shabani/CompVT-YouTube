import torch

SIZE = 64
NAMES = ["background", "ball", "box", "roof"]      # the 4 possible answers

# ---- pictures with 3 shapes, and the right answer for every pixel
def make_pictures(n, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.rand(*shape, generator=g)
    y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE),
                          indexing="ij")
    ground = r(n, 3, 1, 1) + 0.5 * (r(n, 3, 8, 8) - 0.5).repeat_interleave(
        8, dim=2).repeat_interleave(8, dim=3)      # a floor with tiles
    pictures, answer = ground.clone(), torch.zeros(n, SIZE, SIZE).long()
    for i in range(n):
        for _ in range(3):
            kind = int(1 + 3 * r(1))
            size = 7 + 7 * r(1)
            cx, cy = size + (SIZE - 2 * size) * r(2)
            dx, dy = (x - cx).abs(), y - cy
            if kind == 1:                          # a ball
                inside = dx ** 2 + dy ** 2 < size ** 2
            elif kind == 2:                        # a box
                inside = torch.maximum(dx, dy.abs()) < 0.85 * size
            else:                                  # a roof
                inside = (dy.abs() < size) & (dx < (dy + size) / 2)
            pictures[i][:, inside] = r(3, 1)
            answer[i][inside] = kind
    pictures += 0.08 * torch.randn(pictures.shape, generator=g)
    return pictures.clamp(0, 1), answer
