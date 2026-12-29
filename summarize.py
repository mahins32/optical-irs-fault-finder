"""Turn results/runs.csv and results/stress.csv into the tables of the report."""
from pathlib import Path

import numpy as np
import pandas as pd

from irsfault import estimate, fading

STOP = 0.1   # expected number of wrong mirrors in the map at which the diagnosis ends
RES = Path("results")


def curves(runs, by):
    """Share of faults found, false alarms per panel and share of perfect maps."""
    t = runs.groupby(by, sort=False).agg(found=("found", "sum"), missed=("missed", "sum"), false=("false", "mean"),
                                         loss_db=("loss_db", "mean"), runs=("run", "nunique"))
    t["found_share"] = t.found / (t.found + t.missed).clip(lower=1)
    perfect = runs.assign(ok=(runs.missed + runs.false) == 0).groupby(by, sort=False).ok.mean()
    return t.assign(perfect=perfect)[["found_share", "false", "perfect", "loss_db", "runs"]].reset_index()


def stopping(runs):
    """Stop by itself as soon as the expected number of wrong elements is below STOP."""
    rows = []
    for key, r in runs.groupby(["link", "target_loss", "method", "run"], sort=False):
        r = r.sort_values("tests")
        done = r[r.expected_wrong < STOP]
        last = done.iloc[0] if len(done) else r.iloc[-1]
        rows.append((*key, len(done) > 0, last.tests / 1000, last.missed + last.false))
    s = pd.DataFrame(rows, columns=["link", "target_loss", "method", "run", "stopped", "seconds", "wrong"])
    out = s.groupby(["link", "target_loss", "method"], sort=False).agg(
        stopped=("stopped", "mean"), median_s=("seconds", "median"), typical_s=("seconds", lambda v: np.exp(np.log(v).mean())),
        longest_s=("seconds", "max"))
    done = s[s.stopped].assign(ok=lambda x: x.wrong == 0).groupby(["link", "target_loss", "method"])
    return out.join(done.agg(perfect=("ok", "mean"), wrong_elements=("wrong", "mean"))).reset_index()


def describe_fading():
    """Strength of the fading in every record. The noise is measured on the test part in blocks of 2 s."""
    rows = []
    for link in fading.LINKS:
        x = fading.load(link)
        power = np.exp(x[:len(x) // 10000 * 10000].reshape(-1, 10000))
        test = x[int(fading.TRAIN_END * len(x)):]
        noise = []
        for part in test[:len(test) // 2000 * 2000].reshape(-1, 2000):
            taps = estimate.whitening_filter(part)
            noise.append(np.convolve(part, taps, "valid").std() / np.sqrt(taps @ taps))
        rows.append({"link": link, "minutes": len(x) / 60000, "scintillation": np.median(power.var(1) / power.mean(1) ** 2),
                     "deepest_fade_db": -10 * x.min() / np.log(10), "noise": np.median(noise),
                     "noise_low": np.quantile(noise, 0.1), "noise_high": np.quantile(noise, 0.9)})
    return pd.DataFrame(rows)


def main():
    describe_fading().to_csv(RES / "fading.csv", index=False, float_format="%.4g")
    runs = pd.read_csv(RES / "runs.csv")
    c = curves(runs, ["link", "target_loss", "method", "tests"])
    c.round(4).to_csv(RES / "curves.csv", index=False)
    s = stopping(runs[runs.method.isin(["network", "independent"])])
    s.round(3).to_csv(RES / "stopping.csv", index=False)
    kinds = curves(runs[runs.target_loss == 0.5], ["kind", "method", "tests"])
    kinds.round(4).to_csv(RES / "by_kind.csv", index=False)
    print(s.round(2).to_string())
    for sec in (1000, 2000, 4000, 16000):
        x = c[(c.tests == sec) & (c.target_loss == 0.5)]
        print(sec, "\n", x.pivot(index="method", columns="link", values="found_share")[list(fading.LINKS)].round(2),
              "\n", x.pivot(index="method", columns="link", values="false")[list(fading.LINKS)].round(2),
              "\n", x.pivot(index="method", columns="link", values="perfect")[list(fading.LINKS)].round(2))
    if (RES / "stress.csv").exists():
        st = curves(pd.read_csv(RES / "stress.csv"), ["test", "case", "link", "method", "tests"])
        st.round(4).to_csv(RES / "stress_summary.csv", index=False)
        print(st[st.tests.isin([1000, 4000, 16000])].pivot_table(index=["test", "case", "link", "method"], columns="tests",
                                                         values=["found_share", "false"]).round(2).to_string())


if __name__ == "__main__":
    main()
