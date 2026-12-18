import torch
from throws import *
from learn_gap import train
from learn_force import train_force, simulate

N_THROWS = 5            # training throws: try 10 or 30
N_SETS = 20             # repeat with 20 different training sets
NAMES = ["formula alone", "network alone", "formula + gap", "learned force"]
COLORS = [LAVENDER, BLUE, YELLOW, WHITE]

# ---- live: the window (average error so far)
fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")

def show(results):
    mean = np.mean(results, axis=0)
    for ax, title, values in zip(axes, ["new throws", "faster throws"], mean):
        ax.clear()
        bars = ax.barh(NAMES, values, color=COLORS)
        ax.bar_label(bars, fmt=" %.2f m", color=WHITE, fontsize=13)
        ax.invert_yaxis()
        ax.margins(x=0.2)
        ax.set(title=title, xlabel="average error (m)")
    fig.suptitle(f"training set {len(results)} of {N_SETS}", color=YELLOW)
    refresh(fig)

results = []
for seed in range(N_SETS):
    rng = np.random.default_rng(seed)
    inputs, real, simple = measure(random_throws(rng, N_THROWS), rng)

    alone = train(inputs, real, seed)
    gap = train(inputs, real - simple, seed)
    force = train_force(inputs, real, seed)

    # ---- test on 100 new throws, and on 100 faster ones
    errors = []
    for slowest, fastest in [(10, 20), (22, 26)]:
        throws = random_throws(rng, 100, slowest, fastest)
        x, y, f = measure(throws, rng, noise=0)
        with torch.no_grad():
            path = simulate(force, x).numpy()
        errors.append([error(f, y), error(alone(x), y),
                       error(f + gap(x), y), error(path, y)])
    results.append(errors)
    show(results)

print(f"average error, {N_THROWS} training throws, {N_SETS} training sets")
print(f"{'':16}new throws   faster throws")
for name, new, fast in zip(NAMES, *np.mean(results, axis=0)):
    print(f"{name:16}{new:8.2f} m {fast:12.2f} m")
np.save(HERE / f"results_{N_THROWS}.npy", results)
fig.savefig(HERE / "compare.png", dpi=110)
plt.show()
