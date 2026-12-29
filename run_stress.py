"""Stress tests: things that the main experiment leaves out.

    air      the air also disturbs the phase of every element (simulated Kolmogorov screens)
    shapes   fault shapes that the network never saw in training
    count    more broken elements than expected
    size     panels with 64 to 576 elements
    weights  the beam is not where, or not as wide as, the estimator believes
    flip     the half-wave step is wrong
    slow     tests of 10 ms on the two 500 m records
"""
import itertools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from irsfault import fading, learn, methods, panel

LOSS = 0.5
TIMES = (500, 1000, 2000, 4000, 8000, 16000)
BOTH = ["network", "independent"]


def cases():
    out = [("air", f"{r}", {"air": r, "link": "42 m"}) for r in (0.5, 1.0, 2.0)]
    out += [("shapes", s, {"kind": s, "link": k}) for s in ("disc", "crack", "frame corner") for k in ("42 m", "chamber mixed A")]
    out += [("count", f"{c}", {"share": c, "link": "chamber heat"}) for c in (0.0, 0.10, 0.20, 0.30)]
    out += [("size", f"{n}", {"side": n, "link": "chamber heat"}) for n in (8, 12, 16, 24)]
    out += [("weights", name, {"beam": w, "shift": d, "link": "42 m"}) for name, w, d in
            (("exact", 1.0, 0.0), ("beam 20% wider", 1.2, 0.0), ("beam 20% narrower", 0.8, 0.0),
             ("shifted 10%", 1.0, 0.1), ("shifted 20%", 1.0, 0.2))]
    out += [("flip", f"{e}", {"step": e, "link": "42 m"}) for e in (0.05, 0.10, 0.20)]
    out += [("slow", k, {"link": k, "times": TIMES[:4]}) for k in fading.SLOW_LINKS]
    return out


def odd_shape(side, kind, rng):
    """Fault maps outside the training set."""
    y, x = np.mgrid[:side, :side]
    a, b = rng.uniform(3, side - 4, 2)
    if kind == "disc":
        mask = (x - a) ** 2 + (y - b) ** 2 < rng.uniform(1.5, 2.6) ** 2
    elif kind == "crack":     # a slanted line, one element wide, half a panel long
        t = rng.uniform(0.3, np.pi / 2 - 0.3) * rng.choice([-1, 1])
        along, across = (x - a) * np.cos(t) + (y - b) * np.sin(t), (y - b) * np.cos(t) - (x - a) * np.sin(t)
        mask = (np.abs(across) < 0.6) & (np.abs(along) < side / 4)
    else:                     # triangle at one corner of the panel
        mask = x + y < rng.integers(3, 6)
        mask = np.rot90(mask, rng.integers(4))
    broken = mask.ravel()
    r = np.where(rng.random(side * side) < 0.3, 0, np.exp(2j * np.pi * rng.random(side * side)))
    return 1.0 - broken, r * broken


def shifted_weights(side, beam, shift):
    from scipy.special import erf
    pitch = 2 / side
    c = -1 + pitch * (np.arange(side) + 0.5)
    line = lambda s: erf((c - s + pitch / 2) / beam) - erf((c - s - pitch / 2) / beam)
    g = np.outer(line(0), line(shift)).ravel()
    return g / g.sum()


def part(test, name, s, seed, folder):
    file = folder / f"{test}_{name.replace(' ', '_').replace('%', '')}_{s['link'].replace(' ', '_')}_{seed}.csv"
    if file.exists():
        return
    torch.set_num_threads(1)
    rng = np.random.default_rng([31, zlib.crc32(f"{test}{s['link']}".encode()), seed])
    side, times, link = s.get("side", 16), s.get("times", TIMES), s["link"]
    believed = panel.weights(side)
    g = shifted_weights(side, s["beam"], s["shift"]) if "beam" in s else believed
    kind = s.get("kind", panel.KINDS[seed % 3])
    if kind in panel.KINDS:
        share = s.get("share", 0.05)
        health, r = panel.break_elements(side, kind, rng, share) if share else (np.ones(side ** 2), np.zeros(side ** 2, complex))
    else:
        health, r = odd_shape(side, kind, rng)
    noise = fading.cut(fading.load(link), max(times), rng)
    power_of = None
    if "air" in s:      # 5 m/s of wind over a 22 cm panel moves the air by 0.022 panels per test
        phase = fading.moving_phase(side, max(times), 1 / s["air"], 0.022, rng)
        air = np.exp(1j * phase)
        power_of = lambda f: np.abs((((1 - 2.0 * f) * health + r) * air) @ g) ** 2
    if "step" in s:     # the flip misses half a wave by a different error for every element
        wrong = np.exp(1j * np.pi * (1 + s["step"] * rng.normal(size=side ** 2)))
        power_of = lambda f: np.abs(np.where(f, wrong, 1) @ (g * health) + (g * r).sum()) ** 2
    rows = list(methods.run(noise, health, r, g, LOSS, rng, learn.load(), BOTH, times, believed, power_of, link))
    pd.DataFrame(rows).assign(test=test, case=name, link=link, run=seed, kind=kind).to_csv(file, index=False)


def main(jobs=4, runs=24):
    folder = Path("results/stress_parts")
    folder.mkdir(parents=True, exist_ok=True)
    work = [(t, n, s, seed, folder) for seed, (t, n, s) in itertools.product(range(runs), cases())]
    Parallel(jobs, verbose=1)(delayed(part)(*w) for w in work)
    pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))]).to_csv("results/stress.csv", index=False)


if __name__ == "__main__":
    main()
