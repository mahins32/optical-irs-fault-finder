"""How much power do faults cost, and how much comes back after the diagnosis?

The working mirrors are shifted together so that their light is in phase with the light of the
stuck ones. The estimator gives the size of that shift but not its sign, so two trials are needed.
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from irsfault import estimate, fading, panel, patterns


def one(kind, link, seed, tests=4000):
    rng = np.random.default_rng([41, seed])
    g = panel.weights(16)
    health, r = panel.break_elements(16, kind, rng, share=0.06)
    stuck, working = (g * r).sum(), (g * health).sum()
    flips = patterns.random_flips(tests, patterns.flip_rates(g, 0.5), rng)
    seen = fading.cut(fading.load(link), tests, rng) + np.log(np.abs(panel.field(flips, g, health, r)) ** 2)
    memory = {}
    estimate.fit(seen, flips, g, memory=memory)
    _, real, square = memory["state"]
    angle = np.arctan2(np.sqrt(square), real) if real ** 2 + square > 1e-6 else 0.0
    db = lambda power: 10 * np.log10(power)
    after = max(abs(working * np.exp(1j * s * angle) + stuck) ** 2 for s in (-1, 1))
    return db(abs(working + stuck) ** 2), db(after), db((working + abs(stuck)) ** 2)


if __name__ == "__main__":
    out = {}
    for kind in panel.KINDS:
        v = np.array(Parallel(4)(delayed(one)(kind, k, s) for k in fading.LINKS for s in range(20)))
        out[kind] = {n: {"mean": float(v[:, i].mean()), "worst": float(v[:, i].min())}
                     for i, n in enumerate(("faulty", "after_diagnosis", "best_possible"))}
    Path("results/repair_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
