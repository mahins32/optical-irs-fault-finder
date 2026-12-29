"""Fading of the received power: measured records, and simulated phase screens for the stress test."""
from pathlib import Path

import numpy as np

FILE = Path(__file__).parent.parent / "data/fading.npz"
LINKS = ("chamber fan", "42 m", "chamber heat", "chamber mixed A", "chamber mixed B")   # 1 ms records
SLOW_LINKS = ("500 m night", "500 m day")                                              # 10 ms records
TRAIN_END = 0.55   # everything was tuned on the first part of each record and tested on the rest


def load(name):
    """Natural logarithm of the received power, one value per bin. Empty bins are filled in."""
    with np.load(FILE) as z:
        raw = z[name].astype(float)
    empty = raw == -32768
    if empty.any():
        raw[empty] = np.interp(np.flatnonzero(empty), np.flatnonzero(~empty), raw[~empty])
    return raw * np.log(10) / 1000


def cut(record, tests, rng, part="test"):
    """A random stretch of the record, from the tuning part or from the test part."""
    border = int(TRAIN_END * len(record))
    low, high = (0, border) if part == "tune" else (border, len(record))
    start = rng.integers(low, high - tests + 1)
    return record[start:start + tests]


def phase_screen(size, step, r0, rng, subharmonics=6):
    """Kolmogorov phase screen in radians. r0 and step use the same length unit.

    The structure function comes out about 10% below theory because the grid is finite.
    """
    f = np.fft.fftfreq(size, step)
    fx, fy = np.meshgrid(f, f)
    rho = np.hypot(fx, fy)
    rho[0, 0] = np.inf
    df = 1 / (size * step)
    psd = 0.0229 * r0 ** (-5 / 3) * rho ** (-11 / 3)
    noise = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    screen = np.fft.ifft2(noise * np.sqrt(psd) * df).real * size ** 2
    x = (np.arange(size) - size / 2) * step
    X, Y = np.meshgrid(x, x)
    for p in range(1, subharmonics + 1):   # large eddies that do not fit on the grid
        d = df / 3 ** p
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i or j:
                    a = np.sqrt(0.0229 * r0 ** (-5 / 3) * (d * np.hypot(i, j)) ** (-11 / 3)) * d
                    w = rng.normal() + 1j * rng.normal()
                    screen += (a * w * np.exp(2j * np.pi * d * (i * X + j * Y))).real
    return screen - screen.mean()


def moving_phase(side, tests, r0, wind, rng, fine=4, size=512, remove_tilt=True):
    """Phase error of every element while the air moves across the panel.

    The panel is one unit wide. r0 is in panel widths, wind in panel widths per test.
    Two screens move in different directions. Returns [test, element].
    """
    step = 1 / (side * fine)
    c = (np.arange(side) + 0.5) * fine
    total = np.zeros((tests, side * side))
    X, Y = np.meshgrid(c, c)
    for angle in rng.uniform(0, 2 * np.pi, 2):
        s = phase_screen(size, step, r0 * 2 ** 0.6, rng)
        shift = np.arange(tests) * wind / step
        # The screen repeats at its edges, so the path can wrap around.
        s = _periodic(size, step, r0 * 2 ** 0.6, rng) if tests * wind > size * step / 2 else s
        px = X.ravel() + (shift * np.cos(angle))[:, None] + size / 4
        py = Y.ravel() + (shift * np.sin(angle))[:, None] + size / 4
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        ax, ay = px - ix, py - iy
        at = lambda a, b: s[b % size, a % size]
        total += ((1 - ax) * (1 - ay) * at(ix, iy) + ax * (1 - ay) * at(ix + 1, iy)
                  + (1 - ax) * ay * at(ix, iy + 1) + ax * ay * at(ix + 1, iy + 1))
    if remove_tilt:   # the pointing system of the link follows the average tilt
        B = np.stack([np.ones(side * side), X.ravel() - X.mean(), Y.ravel() - Y.mean()], 1)
        total -= total @ B @ np.linalg.pinv(B)
    return total


def _periodic(size, step, r0, rng):
    return phase_screen(size, step, r0, rng, subharmonics=0)
