from pathlib import Path
import torch
import matplotlib.pyplot as plt
from scenes import load_digits, make_pages, make_answer
from detector import Detector, loss_fn, iou, read_boxes
from live_style import *

HERE = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
pages, objects = make_pages(*load_digits(train=True), 10000, seed=0)
new_pages, new_objects = make_pages(*load_digits(train=False), 500, seed=1)
answer = [a.to(device) for a in make_answer(objects)]
pages, new_pages = pages.to(device), new_pages.to(device)

net = Detector().to(device)
steps = 2000
opt = torch.optim.Adam(net.parameters())
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 0.004, total_steps=steps + 1)

# ---- count: how many digits did we find, and how many boxes are wrong?
def exam():
    total = found = drawn = 0
    results = []
    there, box, kind = (out.cpu() for out in net(new_pages))
    for i, truth in enumerate(new_objects):
        boxes, digit, score = read_boxes(there[i], box[i], kind[i])
        results.append((boxes, digit))
        total, drawn = total + len(truth), drawn + len(boxes)
        for t in truth:                         # good box, right digit?
            if len(boxes):
                good = (iou(boxes, t[:4]) > 0.5) & (digit == t[4])
                found += int(good.any())
    return results, 100 * found / total, 100 * found / max(drawn, 1)

# ---- live: four new pages, with the boxes
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
for step in range(steps + 1):
    net.train()
    pick = torch.randint(0, len(pages), (64,), device=device)
    loss = loss_fn(net(pages[pick]), [a[pick] for a in answer])
    opt.zero_grad()
    loss.backward()
    opt.step()
    plan.step()
    if step % 100 == 0:
        net.eval()
        with torch.no_grad():
            results, share, clean = exam()
        for ax, page, (boxes, digit) in zip(axes, new_pages.cpu(), results):
            ax.clear()
            ax.imshow(page[0], cmap="gray")
            ax.set(xticks=[], yticks=[])
            for (x0, y0, x1, y1), d in zip(boxes.tolist(), digit.tolist()):
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           fill=False, ec=YELLOW, lw=2.5))
                ax.text(x0, y0 - 1, d, color=YELLOW, fontsize=16)
        fig.suptitle(f"step {step}: {share:.1f}% of the digits found")
        refresh(fig)

print(f"digits found: {share:.1f}%   boxes that are right: {clean:.1f}%")
torch.save(net.state_dict(), HERE / "detector.pt")
fig.savefig(HERE / "pages.png", dpi=110)
plt.show()             # keep the window open until it is closed
