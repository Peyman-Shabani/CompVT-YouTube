from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from bayesopt import predict, promise
from live_style import *

HERE = Path(__file__).parent
LOW, HIGH = 140, 220                    # the oven, in degrees Celsius

def taste(heat):                        # the secret we want to find
    return (4 * np.exp(-((heat - 156) / 9) ** 2)
            + 9 * np.exp(-((heat - 190) / 11) ** 2))

if __name__ == "__main__":
    heat = np.linspace(LOW, HIGH, 401)[:, None]
    x = np.array([[145.0], [155.0], [210.0]])       # the first three batches
    y = taste(x[:, 0])
    fig, (top, low) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   layout="constrained")
    for batch in range(4, 9):
        guess, unsure = predict(x, y, heat, length=10)
        hope = promise(guess, unsure, y.max())
        pick = heat[hope.argmax()]
        top.clear(), low.clear()
        top.fill_between(heat[:, 0], guess - 2 * unsure, guess + 2 * unsure,
                         color=LAVENDER, alpha=0.35)
        top.plot(heat[:, 0], guess, color=LAVENDER, lw=3)
        top.plot(x[:, 0], y, "o", color=YELLOW, ms=11)
        top.set(ylabel="taste", ylim=(-8, 16))
        low.plot(heat[:, 0], hope, color=YELLOW, lw=3)
        low.axvline(pick[0], color=WHITE, ls="--")
        low.set(xlabel="oven temperature", ylabel="promise")
        refresh(fig, 1.5)
        x = np.vstack([x, pick])
        y = np.append(y, taste(pick[0]))
        print(f"batch {batch}: {pick[0]:.0f} degrees, taste {y[-1]:.1f}")
    print(f"best: {x[y.argmax()][0]:.0f} degrees, taste {y.max():.1f}")
    fig.savefig(HERE / "cookies.png", dpi=110)
    plt.show()         # keep the window open until it is closed
