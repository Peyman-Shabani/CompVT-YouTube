import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BG, PANEL = "#0b0817", "#06050f"
YELLOW, PURPLE, LAVENDER = "#f1b600", "#6b38bd", "#a880fa"
WHITE, GREY, RED = "#f5f3ff", "#8f88a8", "#ff6b6b"

# yellow = negative, dark = zero, purple = positive
W_MAP = LinearSegmentedColormap.from_list("w", [YELLOW, PANEL, LAVENDER])
# dark = nothing found, yellow = found
H_MAP = LinearSegmentedColormap.from_list("h", [PANEL, YELLOW, WHITE])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": WHITE, "axes.labelcolor": GREY, "axes.edgecolor": "#3a3358",
    "xtick.color": GREY, "ytick.color": GREY, "font.size": 11,
    "legend.facecolor": BG, "legend.edgecolor": "#3a3358",
    "figure.raise_window": False,      # do not steal the focus
})


def refresh(fig, seconds=0.001):
    # redraw the window; if it was closed, the script simply carries on
    if plt.fignum_exists(fig.number):
        fig.canvas.draw_idle()
        plt.pause(seconds)
