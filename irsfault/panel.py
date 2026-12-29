"""The reflecting panel: how much each element contributes, and how elements fail."""
import numpy as np
from scipy.special import erf

KINDS = ("scattered", "line", "block")


def weights(side, beam=1.0, fill=1.0):
    """Share of the received field that each element delivers when all are in phase.

    The panel spans [-1, 1] in both directions. The laser spot and the mode of the
    receiving fiber, traced back to the panel, are Gaussian. `beam` is the 1/e
    radius of their product. Each share is the integral of that product over one tile.
    """
    pitch = 2 / side
    centre = -1 + pitch * (np.arange(side) + 0.5)
    half = np.sqrt(fill) * pitch / 2
    line = erf((centre + half) / beam) - erf((centre - half) / beam)
    g = np.outer(line, line).ravel()
    return g / g.sum()


def break_elements(side, kind, rng, share=0.04, dead=0.3):
    """Returns (health, reflection). Health is 1 for working elements and 0 for broken ones.

    A broken element ignores commands. It either reflects nothing (dead) or reflects
    with a fixed unknown phase (stuck). Scattered faults are independent. A line is a
    failed row or column driver, so its elements share one state. A block is local
    damage such as a chip or dirt.
    """
    n = side * side
    grid = np.arange(n).reshape(side, side)
    count = max(2, round(share * n))
    if kind == "scattered":
        broken = rng.choice(n, count, replace=False)
        state = np.exp(2j * np.pi * rng.random(count))
        state[rng.random(count) < dead] = 0
    elif kind == "line":
        lines = max(1, round(count / side))
        both = np.concatenate([grid, grid.T])
        picked = both[rng.choice(2 * side, lines, replace=False)]
        broken, first = np.unique(picked, return_index=True)
        one = np.where(rng.random(lines) < dead, 0, np.exp(2j * np.pi * rng.random(lines)))
        state = one[first // side]
    elif kind == "block":
        h = int(np.clip(round(np.sqrt(count) * rng.uniform(0.6, 1.6)), 1, side))
        w = int(np.clip(round(count / h), 1, side))
        a, b = rng.integers(0, side - h + 1), rng.integers(0, side - w + 1)
        broken = grid[a:a + h, b:b + w].ravel()
        state = np.exp(2j * np.pi * rng.random(len(broken)))
        state[rng.random(len(broken)) < dead] = 0
    else:
        raise ValueError(kind)
    health, reflection = np.ones(n), np.zeros(n, complex)
    health[broken] = 0
    reflection[broken] = state
    return health, reflection


def field(flips, g, health, reflection, phase_error=0.0):
    """Received field for every test pattern. flips: [test, element], 1 = shifted by half a wave."""
    sign = 1 - 2.0 * flips
    working = g * health * np.exp(1j * np.asarray(phase_error))
    return sign @ working + (g * reflection).sum()
