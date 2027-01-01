from pathlib import Path
import matplotlib.pyplot as plt
from maze import *
from qlearning import learn, best_path
from live_style import *

HERE = Path(__file__).parent
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")

# ---- live: the best number in every place, and the steps per try
def watch(k, Q, lengths):
    if k % 5 and k > 20:
        return
    picture = np.full((ROWS, COLS), np.nan)
    for row in range(ROWS):
        for col in range(COLS):
            if MAZE[row][col] != "#":
                picture[row, col] = Q[row, col].max()
    axes[0].clear()
    axes[0].imshow(picture, cmap="plasma", vmin=-12, vmax=10)
    path = best_path(Q)
    if path[-1] == GOAL:
        rows, cols = zip(*path)
        axes[0].plot(cols, rows, color=WHITE, lw=4)
    axes[0].set(title=f"try {k + 1}", xticks=[], yticks=[])
    axes[1].clear()
    axes[1].plot(range(1, len(lengths) + 1), lengths, color=YELLOW, lw=2)
    axes[1].set(xlabel="try", ylabel="steps to the goal", yscale="log")
    refresh(fig, 0.05)

Q, lengths = learn(watch=watch)
print("first try:", lengths[0], "steps")
print("last 50 tries:", round(np.mean(lengths[-50:]), 1), "steps on average")
print("best path:", len(best_path(Q)) - 1, "steps")
fig.savefig(HERE / "maze.png", dpi=110)
plt.show()             # keep the window open until it is closed
