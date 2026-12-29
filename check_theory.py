"""Numerical checks of the statements in the report.

1. Two different fault maps with the same broken field cannot be told apart from power.
2. The information limit holds for every kind of pattern, and the proposed flips come close to it.
3. The estimator reaches the predicted error in white noise.
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from irsfault import estimate, panel, patterns

SIDE, SIGMA = 16, 0.01


def limit(g, factor, tests, sigma=SIGMA):
    """Largest information that the worst element can have."""
    return 4 * tests * factor / (sigma ** 2 * np.sum(1 / g))


def information(theta, g, sigma=SIGMA):
    """Information about every element for any phase patterns [test, element], healthy panel."""
    s = np.exp(1j * theta)
    y = s @ g
    u = (s * (y.conj() / np.abs(y) ** 2)[:, None]).real
    return 4 * g ** 2 * ((u - u.mean(0)) ** 2).sum(0) / sigma ** 2, np.mean(np.abs(y) ** -2.0) - 1


def pattern_checks(g, rng, tests=6000):
    n = len(g)
    kinds = {}
    for loss in (0.1, 0.5, 1.0, 2.0):
        kinds[f"equal flips {loss} dB"] = np.pi * patterns.random_flips(tests, patterns.flip_rates(g, loss, False), rng)
        kinds[f"weighted flips {loss} dB"] = np.pi * patterns.random_flips(tests, patterns.flip_rates(g, loss), rng)
        kinds[f"small random phases {loss} dB"] = rng.normal(0, np.sqrt(loss / 4.343), (tests, n))
        a = np.arccos(1 - 2 * patterns.flip_rates(g, loss, False)[0])
        kinds[f"two-level phases {loss} dB"] = a * rng.choice([-1, 1], (tests, n))
    kinds["half flipped (Hadamard-like)"] = np.pi * (rng.random((tests, n)) < 0.5)
    out = {}
    for name, theta in kinds.items():
        info, factor = information(theta, g)
        out[name] = {"loss_db": float(-10 * np.log10(np.mean(np.abs(np.exp(1j * theta) @ g) ** 2))),
                     "worst_over_limit": float(info.min() / limit(g, factor, tests)),
                     "sum_over_limit": float((info / g).sum() * SIGMA ** 2 / (4 * tests * factor))}
    return out


def error(side, loss, tests, seed):
    rng = np.random.default_rng([21, seed])
    g = panel.weights(side)
    health, reflection = panel.break_elements(side, panel.KINDS[seed % 3], rng)
    flips = patterns.random_flips(tests, patterns.flip_rates(g, loss), rng)
    seen = np.log(np.abs(panel.field(flips, g, health, reflection)) ** 2) + rng.normal(0, SIGMA, tests)
    llr, info = estimate.evidence(*estimate.fit(seen, flips, g), trust=1.0)
    predicted = limit(g, patterns.information_factor(flips, g), tests)
    return np.mean((llr / info + 0.5 - health) ** 2) * predicted


def main():
    rng = np.random.default_rng(3)
    g = panel.weights(SIDE)
    # 1. same broken field, different maps that are equal on the working elements
    flips = patterns.random_flips(4000, patterns.flip_rates(g, 0.5), rng)
    h = np.ones(SIDE ** 2)
    h[[40, 41]] = 0
    a = np.zeros(SIDE ** 2, complex)
    b = a.copy()
    a[[40, 41]] = np.exp(1j * np.array([0.3, 0.3 + np.arccos(-g[40] / (2 * g[41]))]))  # total has the size of one element
    b[41] = (g * a).sum() / g[41]
    gap = np.abs(np.abs(panel.field(flips, g, h, a)) ** 2 - np.abs(panel.field(flips, g, h, b)) ** 2).max()
    # 3. error against the limit, for several sizes, losses and test counts
    cases = [(16, 0.5, 2000), (16, 0.5, 8000), (16, 0.1, 8000), (16, 1.0, 4000), (8, 0.5, 2000), (24, 0.5, 8000)]
    ratio = Parallel(4)(delayed(error)(*c, s) for c in cases for s in range(12))
    ratio = np.array(ratio).reshape(len(cases), 12)
    out = {"same_field_power_gap": float(gap), "patterns": pattern_checks(g, rng),
           "squared_error_over_limit": [{"side": c[0], "loss_db": c[1], "tests": c[2], "ratio": float(np.median(r))}
                                        for c, r in zip(cases, ratio)]}
    Path("results/theory_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
