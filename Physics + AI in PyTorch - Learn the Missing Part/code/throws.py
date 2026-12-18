import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from live_style import *

HERE = Path(__file__).parent
G = 9.81            # gravity (m/s^2)
K = 0.0201          # air resistance of a tennis ball (1/m)

# ---- the simple formula: gravity only
def formula(v, angle, t):
    a = np.radians(angle)
    x = v * np.cos(a) * t
    y = v * np.sin(a) * t - 0.5 * G * t ** 2
    return np.stack([x, y], axis=-1)

# ---- the "real" ball: gravity and air resistance, in tiny time steps
def real_throw(v, angle, dt=0.001):
    a = math.radians(angle)
    x, y = 0.0, 0.0
    vx, vy = v * math.cos(a), v * math.sin(a)
    path = [(x, y)]
    while y >= 0:
        speed = math.hypot(vx, vy)
        x, y = x + vx * dt, y + vy * dt
        vx, vy = (vx - K * speed * vx * dt,
                  vy - K * speed * vy * dt - G * dt)
        path.append((x, y))
    return np.arange(len(path)) * dt, np.array(path)

# ---- measure some throws: 20 points on each path
def measure(throws, rng, noise=0.05):
    inputs, real, simple = [], [], []
    for v, angle in throws:
        t, path = real_throw(v, angle)
        i = np.linspace(0, len(t) - 1, 20).astype(int)
        inputs.append([(v, angle, time) for time in t[i]])
        points = path[i]
        if noise:
            points = points + rng.normal(0, noise, (20, 2))
        real.append(points)
        simple.append(formula(v, angle, t[i]))
    return np.array(inputs), np.array(real), np.array(simple)

def random_throws(rng, n, slowest=10, fastest=20):
    speed = rng.uniform(slowest, fastest, n)
    angle = rng.uniform(25, 65, n)
    return np.stack([speed, angle], axis=-1)

# ---- average distance between two paths, in meters
def error(prediction, real):
    return np.linalg.norm(prediction - real, axis=-1).mean()


if __name__ == "__main__":
    v, angle = 17, 58
    t, real = real_throw(v, angle)
    simple = formula(v, angle, t)

    # ---- live: both balls fly at the same time
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    ax.set(xlim=(0, 28), ylim=(0, 12), aspect="equal",
           xlabel="distance (m)", ylabel="height (m)")
    line_s, = ax.plot([], [], color=LAVENDER, lw=4, label="simple formula")
    line_r, = ax.plot([], [], color=WHITE, lw=4, label="real ball")
    ax.legend(loc="upper left")
    for n in range(1, len(t) + 40, 40):
        line_s.set_data(*simple[:n].T)
        line_r.set_data(*real[:n].T)
        refresh(fig, 0.02)

    landing = v ** 2 * math.sin(2 * math.radians(angle)) / G
    print(f"real ball lands at    {real[-1, 0]:.1f} m")
    print(f"formula says          {landing:.1f} m")
    fig.savefig(HERE / "throws.png", dpi=110)
    plt.show()
