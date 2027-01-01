import numpy as np

# ---- # is a wall, S is the start, and G is the goal
MAZE = ["S..#....",
        ".#.#.##.",
        ".#...#..",
        ".####.#.",
        "......#.",
        ".##.#...",
        ".#..#.#.",
        "...#..#G"]
ROWS, COLS = len(MAZE), len(MAZE[0])
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left
START, GOAL = (0, 0), (7, 7)

def step(place, move):
    row, col = place[0] + MOVES[move][0], place[1] + MOVES[move][1]
    inside = 0 <= row < ROWS and 0 <= col < COLS
    if not inside or MAZE[row][col] == "#":
        return place, -1.0, False                   # bump: stay here
    if (row, col) == GOAL:
        return (row, col), 10.0, True               # out of the maze!
    return (row, col), -1.0, False                  # every step costs 1
