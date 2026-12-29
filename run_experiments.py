"""Main experiment: every method on the test part of five measured records.

Each finished part is saved in results/parts, so an interrupted run continues where it stopped.
    python run_experiments.py            full run, about 30 minutes on four cores
    python run_experiments.py --quick    small run in results/quick
"""
import argparse
import itertools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from irsfault import fading, learn, methods, panel

SIDE = 16
LOSSES = (0.1, 0.25, 0.5, 1.0)
MAIN_LOSS = 0.5


def part(link, loss, block, runs, folder):
    file = folder / f"{link.replace(' ', '_')}_{loss}_{block}.csv"
    if file.exists():
        return
    torch.set_num_threads(1)
    net, g, record = learn.load(), panel.weights(SIDE), fading.load(link)
    names = list(methods.NAMES) if loss == MAIN_LOSS else ["network", "independent"]
    rows = []
    for run in range(block * runs, (block + 1) * runs):
        rng = np.random.default_rng([11, zlib.crc32(link.encode()), run])   # same faults and fading at every loss
        kind = panel.KINDS[run % 3]
        health, reflection = panel.break_elements(SIDE, kind, rng, share=rng.uniform(0.02, 0.08))
        noise = fading.cut(record, max(methods.TIMES), rng)
        for row in methods.run(noise, health, reflection, g, loss, rng, net, names, link=link):
            rows.append({"link": link, "target_loss": loss, "run": run, "kind": kind, **row})
    pd.DataFrame(rows).to_csv(file, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    out = Path("results/quick" if a.quick else "results")
    folder = out / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(k, MAIN_LOSS, b, 3, folder) for b, k in itertools.product(range(1 if a.quick else 20), fading.LINKS)]
    if not a.quick:
        jobs += [(k, x, b, 3, folder) for x in LOSSES if x != MAIN_LOSS for b in range(10) for k in fading.LINKS]
    Parallel(a.jobs, verbose=1)(delayed(part)(*j) for j in jobs)
    pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))]).to_csv(out / "runs.csv", index=False)


if __name__ == "__main__":
    main()
