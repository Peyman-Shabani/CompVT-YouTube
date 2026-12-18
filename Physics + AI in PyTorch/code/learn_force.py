import torch
from torch import nn
from throws import *

# ---- a network for the missing force: velocity to acceleration
def new_network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, 32), nn.Tanh(),
                         nn.Linear(32, 32), nn.Tanh(),
                         nn.Linear(32, 2))

def acceleration(net, velocity):
    gravity = torch.tensor([0.0, -G])
    return gravity + 10 * net(velocity / 15)

# ---- simulate the throws, using gravity + the network
def simulate(net, inputs, small_steps=2):
    inputs = torch.tensor(inputs, dtype=torch.float32)
    v, angle = inputs[:, 0, 0], torch.deg2rad(inputs[:, 0, 1])
    velocity = torch.stack([v * angle.cos(), v * angle.sin()], dim=1)
    position = torch.zeros_like(velocity)
    dt = inputs[:, -1:, 2] / (19 * small_steps)
    path = [position]
    for i in range(19 * small_steps):
        middle = velocity + acceleration(net, velocity) * dt / 2
        position = position + middle * dt
        velocity = velocity + acceleration(net, middle) * dt
        if (i + 1) % small_steps == 0:
            path.append(position)
    return torch.stack(path, dim=1)

# ---- train: the simulated paths must match the measured paths
def train_force(inputs, real, seed, steps=600, watch=None):
    net = new_network(seed)
    real = torch.tensor(real, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        if watch and step % 10 == 0:
            watch(step, net)
        loss = ((simulate(net, inputs) - real) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        slower.step()
    return net


if __name__ == "__main__":
    SEED = 17
    rng = np.random.default_rng(SEED)
    inputs, real, _ = measure(random_throws(rng, 5), rng)

    # ---- a much faster throw than in training: 25 m/s
    fast_in, fast_real, fast_simple = measure([(25, 50)], rng, noise=0)

    # ---- live: the window (left: the fast throw, right: the force)
    fig, (ax, ax_f) = plt.subplots(1, 2, figsize=(15, 6),
                                   layout="constrained")
    for path in real:
        ax.plot(*path.T, "o", color=GREY, ms=3)
    ax.plot(*fast_simple[0].T, "--", color=LAVENDER, label="formula")
    ax.plot(*fast_real[0].T, color=WHITE, lw=4, label="real")
    line_p, = ax.plot([], [], color=YELLOW, lw=4,
                      label="gravity + learned force")
    ax.set(xlim=(0, 55), ylim=(-1, 22), title="a faster throw")
    ax.legend(loc="upper right")

    speeds = torch.linspace(0, 25, 100)
    forward = torch.stack([speeds, 0 * speeds], dim=1)
    ax_f.plot(speeds, K * speeds ** 2, color=WHITE, lw=4,
              label="real air resistance")
    line_f, = ax_f.plot([], [], color=YELLOW, lw=4, label="learned")
    ax_f.axvspan(0, 20, color=PURPLE, alpha=0.2)
    ax_f.set(xlabel="speed (m/s)", ylabel="slowing down (m/s^2)",
             ylim=(-1, 14), title="the missing force")
    ax_f.legend(loc="upper left")

    def watch(step, net):
        with torch.no_grad():
            line_p.set_data(*simulate(net, fast_in)[0].T)
            line_f.set_data(speeds, -10 * net(forward / 15)[:, 0])
        fig.suptitle(f"training step {step}", color=YELLOW, fontsize=16)
        refresh(fig)

    net = train_force(inputs, real, SEED, watch=watch)
    with torch.no_grad():
        path = simulate(net, fast_in).numpy()
    print("error on the faster throw")
    print(f"formula alone             {error(fast_simple, fast_real):.2f} m")
    print(f"gravity + learned force   {error(path, fast_real):.2f} m")
    fig.savefig(HERE / "learn_force.png", dpi=110)
    plt.show()
