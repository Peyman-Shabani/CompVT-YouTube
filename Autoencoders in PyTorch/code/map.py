import torch
import matplotlib.pyplot as plt
from autoencoder import *
from live_style import *

X_new, y_new = load(train=False)
net = Autoencoder(2).to(device)
net.load_state_dict(torch.load(HERE / "net_2.pt", map_location=device))

# ---- two numbers per digit: draw every digit as one point
with torch.no_grad():
    code = net.encoder(X_new).cpu()

fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
points = axes[0].scatter(*code.T, c=y_new, cmap="tab10", s=3)
fig.colorbar(points, ax=axes[0], ticks=range(10))
axes[0].set(title="10,000 new digits", xlabel="first number",
            ylabel="second number")

# ---- live: walk from one digit to another, and draw every stop
start = code[(y_new == 1).nonzero()[3].item()]
end = code[(y_new == 0).nonzero()[3].item()]
marker, = axes[0].plot([], [], "o", ms=14, mfc=YELLOW, mec=WHITE)
image = axes[1].imshow(torch.zeros(28, 28), cmap="gray", vmin=0, vmax=1)
axes[1].set(xticks=[], yticks=[], title="what the decoder draws here")
for step in range(61):
    here = start + (end - start) * step / 60
    marker.set_data([here[0]], [here[1]])
    with torch.no_grad():
        picture = net.decoder(here.to(device)[None])
    image.set_data(picture.view(28, 28).cpu())
    refresh(fig, 0.05)

fig.savefig(HERE / "map.png", dpi=110)
plt.show()             # keep the window open until it is closed
