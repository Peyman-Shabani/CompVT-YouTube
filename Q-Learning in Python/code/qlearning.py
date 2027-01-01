import numpy as np
from maze import *

def learn(tries=300, alpha=0.5, gamma=0.95, explore=0.1, seed=0, watch=None):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))           # one number per place and move
    lengths = []
    for k in range(tries):
        place, done, steps = START, False, 0
        while not done and steps < 1000:
            # 1. choose: mostly the best move, sometimes a random one
            if rng.random() < explore:
                move = rng.integers(4)
            else:
                best = np.flatnonzero(Q[place] == Q[place].max())
                move = rng.choice(best)
            # 2. take the step, and see what happens
            new, reward, done = step(place, move)
            # 3. learn from it
            target = reward + gamma * Q[new].max() * (not done)
            Q[place][move] += alpha * (target - Q[place][move])
            place, steps = new, steps + 1
        lengths.append(steps)
        if watch:
            watch(k, Q, lengths)
    return Q, lengths

def best_path(Q):
    place, path, done = START, [START], False
    while not done and len(path) < 100:
        place, _, done = step(place, Q[place].argmax())
        path.append(place)
    return path
