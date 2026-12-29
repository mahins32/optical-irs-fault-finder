"""Choose the two free constants on the tuning part of the records only.

TRUST (irsfault/estimate.py): how much of the reported information to believe.
PENALTY (irsfault/methods.py): strength of the LASSO penalty, chosen for every link separately.
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from irsfault import estimate, fading, panel, patterns


def one(link, seed):
    rng = np.random.default_rng([5, seed])
    g = panel.weights(16)
    health, reflection = panel.break_elements(16, panel.KINDS[seed % 3], rng, share=rng.uniform(0.02, 0.08))
    x = fading.cut(fading.load(link), 8000, rng, "tune")
    out = {}
    flips = patterns.random_flips(8000, patterns.flip_rates(g, 0.5), rng)
    seen = x + np.log(np.abs(panel.field(flips, g, health, reflection)) ** 2)
    for t in (2000, 8000):
        llr, info = estimate.evidence(*estimate.fit(seen[:t], flips[:t], g), trust=1.0)
        out[f"z2_{t}"] = float(np.mean((llr / info + 0.5 - health) ** 2 * info))
    flips = patterns.random_flips(8000, patterns.flip_rates(g, 0.5, False), rng)
    seen = x + np.log(np.abs(panel.field(flips, g, health, reflection)) ** 2)
    for c in (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5):
        broken = estimate.lasso(seen, flips, g, c) > 0.5
        out[f"lasso_{c}"] = int((broken != (health < 0.5)).sum())
    return {"link": link, **out}


if __name__ == "__main__":
    rows = Parallel(4)(delayed(one)(k, s) for k in fading.LINKS for s in range(18))
    keys = [k for k in rows[0] if k != "link"]
    table = {k: {n: float(np.mean([r[n] for r in rows if r["link"] == k])) for n in keys} for k in fading.LINKS}
    z2 = np.mean([[r["z2_2000"], r["z2_8000"]] for r in rows])
    penalty = {k: float(min((n for n in keys if n.startswith("lasso")), key=v.get)[6:]) for k, v in table.items()}
    result = {"trust": round(1 / z2, 2), "penalty": penalty, "by_link": table}
    Path("results/tuning.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
