import torch
from torch import nn
from throws import *

# ---- inputs (speed, angle, time), scaled to a size of about 1
def scale(inputs):
    x = (inputs - np.array([15, 45, 1])) / np.array([3, 12, 0.6])
    return torch.tensor(x, dtype=torch.float32)

# ---- train a small network: (speed, angle, time) to (x, y)
def train(inputs, target, seed, steps=4000, watch=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(),
                        nn.Linear(32, 32), nn.Tanh(),
                        nn.Linear(32, 2))
    target = target.reshape(-1, 2)
    mean, std = target.mean(0), target.std(0)
    x = scale(inputs.reshape(-1, 3))
    y = torch.tensor((target - mean) / std, dtype=torch.float32)

    def predict(inputs):
        with torch.no_grad():
            return net(scale(inputs)).numpy() * std + mean

    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        if watch and step % 50 == 0:
            watch(step, predict)
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        slower.step()
    return predict


if __name__ == "__main__":
    SEED = 17
    rng = np.random.default_rng(SEED)
    inputs, real, simple = measure(random_throws(rng, 5), rng)

    # ---- a new throw, not used in training
    new_in, new_real, new_simple = measure([(17, 58)], rng, noise=0)
    new_in, new_real, new_simple = new_in[0], new_real[0], new_simple[0]

    # ---- live: the window (left: whole path, right: formula + gap)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
    lines = []
    for ax, name, color in zip(axes, ["network alone", "formula + network"],
                               [BLUE, YELLOW]):
        for path in real:
            ax.plot(*path.T, "o", color=GREY, ms=3)
        ax.plot(*new_simple.T, "--", color=LAVENDER, label="formula")
        ax.plot(*new_real.T, color=WHITE, lw=4, label="real")
        lines += ax.plot([], [], color=color, lw=4, label=name)
        ax.set(xlim=(0, 27), ylim=(-1, 13), aspect="equal", title=name)
        ax.legend(loc="upper right")

    def watch_alone(step, predict):
        lines[0].set_data(*predict(new_in).T)
        fig.suptitle(f"training step {step:,}", color=YELLOW, fontsize=16)
        refresh(fig)

    def watch_gap(step, predict):
        lines[1].set_data(*(new_simple + predict(new_in)).T)
        fig.suptitle(f"training step {step:,}", color=YELLOW, fontsize=16)
        refresh(fig)

    # ---- option 1: the network learns the whole path
    alone = train(inputs, real, SEED, watch=watch_alone)

    # ---- option 2: the network learns only the gap
    gap = train(inputs, real - simple, SEED, watch=watch_gap)

    print("error on the new throw")
    print(f"formula alone       {error(new_simple, new_real):.2f} m")
    print(f"network alone       {error(alone(new_in), new_real):.2f} m")
    print(f"formula + network   "
          f"{error(new_simple + gap(new_in), new_real):.2f} m")
    fig.savefig(HERE / "learn_gap.png", dpi=110)
    plt.show()
