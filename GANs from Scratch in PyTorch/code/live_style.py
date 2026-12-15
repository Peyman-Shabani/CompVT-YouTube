import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BG, PANEL = "#0b0817", "#06050f"
YELLOW, PURPLE, LAVENDER = "#f1b600", "#6b38bd", "#a880fa"
WHITE, GREY, RED = "#f5f3ff", "#8f88a8", "#ff6b6b"

# dark = the discriminator says fake, purple = it says real
D_MAP = LinearSegmentedColormap.from_list("d_map", [PANEL, PURPLE])
# dark = background, yellow = ink (fake digits); dark to white (real digits)
FAKE_MAP = LinearSegmentedColormap.from_list("fake", [PANEL, YELLOW])
REAL_MAP = LinearSegmentedColormap.from_list("real", [PANEL, WHITE])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": WHITE, "axes.labelcolor": GREY, "axes.edgecolor": "#3a3358",
    "xtick.color": GREY, "ytick.color": GREY, "font.size": 11,
    "legend.facecolor": BG, "legend.edgecolor": "#3a3358",
    "figure.raise_window": False,      # do not steal the focus at every update
})


def refresh(fig, seconds=0.001):
    """Redraw the window. If it was closed, do nothing: the script carries on."""
    if plt.fignum_exists(fig.number):
        fig.canvas.draw_idle()
        plt.pause(seconds)


def loss_axes(ax, last_step, top):
    """An empty loss chart; returns the two lines to fill in during training."""
    line_D, = ax.plot([], [], color=LAVENDER, lw=2, label="loss_D")
    line_G, = ax.plot([], [], color=YELLOW, lw=2, label="loss_G")
    ax.set(xlim=(0, last_step), ylim=(0, top), xlabel="training step", title="losses")
    ax.grid(alpha=0.12)
    ax.legend(loc="upper right")
    return line_D, line_G
