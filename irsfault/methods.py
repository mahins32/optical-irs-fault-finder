"""One diagnosis run: draw a fault, send the test patterns, and let every method read the power."""
import numpy as np

from . import estimate, learn, panel, patterns

TIMES = (250, 350, 500, 700, 1000, 1400, 2000, 2800, 4000, 5600, 8000, 11200, 16000)
# LASSO penalty in units of the noise threshold. tune.py picks the best one for every link, which
# favours this baseline: the other methods use the same settings everywhere.
PENALTY = {"chamber fan": 0.35, "42 m": 0.2}
NAMES = {"network": "Proposed, learned prior", "independent": "Proposed, independent prior",
         "uniform": "Equal flip rates", "difference": "Difference filter",
         "lasso": "Sparse recovery", "one_by_one": "One by one"}


def score(broken, health):
    """Counts for one map: faults found, faults missed, false alarms."""
    truth = health < 0.5
    return int((broken & truth).sum()), int((~broken & truth).sum()), int((broken & ~truth).sum())


def read(method, log_power, flips, g, link=None, memory=None):
    """Probability that each element is broken, for the methods without the network."""
    if method == "lasso":
        return np.clip(estimate.lasso(log_power, flips, g, PENALTY.get(link, 1.0)), 0, 1)
    if method == "one_by_one":
        llr, _ = estimate.one_by_one_evidence(log_power, len(g), g)
        return learn.independent_probability(llr)
    h, C = estimate.fit(log_power, flips, g, "difference" if method == "difference" else "adaptive", memory=memory)
    return learn.independent_probability(estimate.evidence(h, C)[0])


def run(fading, health, reflection, g, loss_db, rng, net, methods, times=TIMES, assumed_g=None, power_of=None,
        link=None):
    """Yields one row per method and test time. `assumed_g` is what the estimator believes.

    power_of(flips) can replace the panel model, for the stress tests.
    """
    used = g if assumed_g is None else assumed_g
    power_of = power_of or (lambda s: np.abs(panel.field(s, g, health, reflection)) ** 2)
    noise = fading[:max(times)]
    designs = {}

    def design(kind):
        if kind not in designs:
            if kind == "single":
                flips = patterns.one_by_one(len(noise), len(g))
            else:
                flips = patterns.random_flips(len(noise), patterns.flip_rates(used, loss_db, kind == "weighted"), rng)
            designs[kind] = flips, noise + np.log(power_of(flips))
        return designs[kind]

    fits, memory = {}, {m: {} for m in methods}
    shared = {}
    for method in methods:
        kind = {"uniform": "equal", "lasso": "equal", "one_by_one": "single"}.get(method, "weighted")
        flips, seen = design(kind)
        for t in times:
            if method in ("network", "independent"):   # both read the same evidence
                if t not in fits:
                    fits[t] = estimate.evidence(*estimate.fit(seen[:t], flips[:t], used, memory=shared))
                llr, info = fits[t]
                p = learn.broken_probability(net, llr, info) if method == "network" else learn.independent_probability(llr)
            else:
                p = read(method, seen[:t], flips[:t], used, link, memory[method])
            found, missed, false = score(p > 0.5, health)
            yield {"method": method, "tests": t, "found": found, "missed": missed, "false": false,
                   "expected_wrong": float(np.minimum(p, 1 - p).sum()), "loss_db": patterns.loss_db(flips[:t], g)}
