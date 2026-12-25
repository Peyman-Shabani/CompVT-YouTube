import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BG, PANEL = "#0b0817", "#06050f"
YELLOW, LAVENDER, WHITE, GREY = "#f1b600", "#a880fa", "#f5f3ff", "#8f88a8"

# purple = plum, dark = not sure, yellow = lemon
MAP = LinearSegmentedColormap.from_list("m", ["#6b38bd", PANEL, "#b98c00"])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": WHITE, "axes.labelcolor": GREY, "axes.edgecolor": "#3a3358",
    "xtick.color": GREY, "ytick.color": GREY, "font.size": 11,
    "legend.facecolor": BG, "legend.edgecolor": "#3a3358",
    "figure.raise_window": False,      # do not steal the focus
})


def refresh(fig, seconds=0.3):
    # redraw the window; if it was closed, the script simply carries on
    if plt.fignum_exists(fig.number):
        fig.canvas.draw_idle()
        plt.pause(seconds)


def show_regions(ax, predict, X, y, title):
    # colour the whole square with the answer of the model
    g = np.linspace(0, 10, 150)
    a, b = np.meshgrid(g, g)
    p = predict(np.c_[a.ravel(), b.ravel()]).reshape(a.shape)
    ax.clear()
    ax.imshow(p, extent=(0, 10, 0, 10), origin="lower", cmap=MAP,
              vmin=0, vmax=1, aspect="auto")
    ax.scatter(*X[y == 1].T, c=YELLOW, s=22, label="lemon")
    ax.scatter(*X[y == 0].T, c=LAVENDER, s=22, label="plum")
    ax.set(title=title, xlabel="size", ylabel="sweetness")


