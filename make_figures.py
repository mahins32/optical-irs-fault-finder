"""Draw the README and report figures from results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from irsfault import estimate, fading, learn, methods, panel, patterns

ROOT = Path(__file__).parent
RES = ROOT / "results"
INK, GRID = "#1a1a1a", "#e3e3e3"
LOOK = {"network": ("#d9601a", "o", "-"), "independent": ("#2f6db3", "s", "-"), "uniform": ("#1b8a6b", "D", "--"),
        "difference": ("#6b4fb8", "^", "--"), "lasso": ("#a0762a", "v", ":"), "one_by_one": ("#8c8c8c", "X", ":")}
SHADES = {"chamber fan": "#9cc3ea", "42 m": "#5f9ad3", "chamber heat": "#2f6db3", "chamber mixed A": "#1d4a80", "chamber mixed B": "#0d2747"}
OFFSET = {"42 m": -9, "chamber fan": 0}   # fine position of the labels in the time figure
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "text.color": INK,
                     "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "legend.fontsize": 8.5, "legend.frameon": False, "savefig.dpi": 300})
WIDTH = 6.6


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.png")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def ticks(axis, values, unit=""):
    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}{unit}"))


def curves_figure():
    c = pd.read_csv(RES / "curves.csv")
    c = c[c.target_loss == 0.5]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), sharex=True, sharey=True, layout="constrained")
    for ax, link in zip(axes.flat, fading.LINKS):
        for name, (color, marker, style) in LOOK.items():
            d = c[(c.link == link) & (c.method == name)].sort_values("tests")
            ax.plot(d.tests / 1000, 100 * d.found_share, style, color=color, marker=marker, ms=3.2, mew=0,
                    lw=1.7 if name == "network" else 1.1, zorder=4 if name == "network" else 3, label=methods.NAMES[name])
        ax.axhline(95, color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_title(link)
        ax.set_xscale("log")
        ticks(ax.xaxis, (0.25, 1, 4, 16))
        ax.set_ylim(-3, 103)
        grid(ax)
    axes[0, 0].set_ylabel("Faults found (%)")
    axes[1, 0].set_ylabel("Faults found (%)")
    for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
        ax.set_xlabel("Test time (s)")
        ax.tick_params(labelbottom=True)
    axes[1, 2].axis("off")
    axes[1, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(-0.02, 0.5))
    save(fig, "curves")


def maps_figure(seeds=(8, 11)):
    """Two panels in the heated chamber: truth, then what each method believes after 1 s and 4 s."""
    g, net = panel.weights(16), learn.load()
    rows = []
    for kind, s in zip(("line", "block"), seeds):
        rng = np.random.default_rng([77, s])
        health, r = panel.break_elements(16, kind, rng, 0.05)
        noise = fading.cut(fading.load("chamber heat"), 5600, rng)
        flips = patterns.random_flips(5600, patterns.flip_rates(g, 0.5), rng)
        seen = noise + np.log(np.abs(panel.field(flips, g, health, r)) ** 2)
        row = [1 - health]
        for t in (1000, 4000):
            llr, info = estimate.evidence(*estimate.fit(seen[:t], flips[:t], g))
            row += [learn.independent_probability(llr), learn.broken_probability(net, llr, info)]
        rows.append(row)
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH, 2.75), layout="constrained")
    names = ["True fault map", "Independent, 1 s", "Learned, 1 s", "Independent, 4 s", "Learned, 4 s"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("p", ["#f7f7f7", "#f3b48c", "#d9601a", "#7a2f05"])
    for i, row in enumerate(rows):
        for ax, m, name in zip(axes[i], row, names):
            im = ax.pcolormesh(m.reshape(16, 16), cmap=cmap, vmin=0, vmax=1, edgecolors="#dddddd", lw=0.25)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name)
        axes[i, 0].set_ylabel(("Failed driver line", "Local damage")[i])
    bar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    bar.set_label("Chance that the mirror is broken")
    bar.outline.set_linewidth(0.5)
    save(fig, "maps")


def theory_figure():
    """How close each kind of pattern comes to the limit, and time against loss on the measured links."""
    check = json.loads((RES / "theory_check.json").read_text())["patterns"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained")
    looks = {"weighted flips": ("#d9601a", "o", "Weighted flips (proposed)"), "equal flips": ("#1b8a6b", "D", "Equal flips"),
             "small random phases": ("#6b4fb8", "^", "Small phase dither")}
    losses = (0.1, 0.5, 1.0, 2.0)
    for name, (color, marker, label) in looks.items():
        y = [100 * check[f"{name} {x} dB"]["worst_over_limit"] for x in losses]
        a.plot(losses, y, color=color, marker=marker, ms=4.5, mew=0, lw=1.4, label=label)
    a.axhline(100, color=INK, lw=0.8)
    a.text(0.095, 118, "limit for any pattern", fontsize=8.5)
    a.set(xscale="log", yscale="log", ylim=(0.08, 260), xlabel="Link power given up (dB)", ylabel="Information on the\nweakest mirror (% of limit)", title="(a) Which patterns use the light well")
    ticks(a.xaxis, losses)
    ticks(a.yaxis, (0.1, 1, 10, 100))
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.33), labelspacing=0.25)
    grid(a)
    s = pd.read_csv(RES / "stopping.csv")
    s = s[s.method == "network"]
    for link in fading.LINKS:
        d = s[s.link == link].sort_values("target_loss")
        b.plot(d.target_loss, d.typical_s, "-o", color=SHADES[link], ms=4.5, mew=0, lw=1.2)
        b.annotate(link, (d.target_loss.iloc[-1], d.typical_s.iloc[-1]), (7, OFFSET.get(link, -3)), textcoords="offset points", fontsize=8.5)
    x = np.geomspace(0.1, 1.0, 20)
    law = 1 / (10 ** (x / 10) - 1)
    b.plot(x, 7 * law / law[0], color=INK, lw=0.8, ls=(0, (4, 3)))
    b.annotate("slope of the limit", (0.27, 3.0), (4, 3), textcoords="offset points", fontsize=8.5)
    b.axhline(0.258, color="#8c8c8c", lw=0.8)
    b.annotate("as many tests as unknowns", (0.1, 0.258), (0, -10), textcoords="offset points", fontsize=8.5, color="#555555")
    b.set(xscale="log", yscale="log", ylim=(0.18, 12), xlabel="Link power given up (dB)", ylabel="Typical time until the map is done (s)",
          title="(b) Time against loss, measured fading", xlim=(0.085, 4))
    ticks(b.xaxis, (0.1, 0.25, 0.5, 1.0))
    ticks(b.yaxis, (0.25, 0.5, 1, 2, 4, 8))
    grid(b)
    save(fig, "theory")


def stress_figure():
    s = pd.read_csv(RES / "stress_summary.csv")
    s["case"] = s["case"].astype(str)
    show = [("air", "1.0", "42 m", "Air also bends phases, D/r₀ = 1"), ("air", "2.0", "42 m", "Air also bends phases, D/r₀ = 2"),
            ("weights", "beam 20% narrower", "42 m", "Beam 20% narrower than believed"), ("weights", "shifted 20%", "42 m", "Beam shifted by 20%"),
            ("flip", "0.1", "42 m", "Half-wave step wrong by 10%"), ("shapes", "disc", "chamber mixed A", "Unseen shape: disc"),
            ("shapes", "crack", "chamber mixed A", "Unseen shape: slanted crack"), ("shapes", "frame corner", "chamber mixed A", "Unseen shape: corner"),
            ("count", "0.2", "chamber heat", "20% of mirrors broken"), ("count", "0.3", "chamber heat", "30% of mirrors broken")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True, layout="constrained")
    y = np.arange(len(show))[::-1]
    for ax, column, factor, title in ((axes[0], "found_share", 100, "Faults found (%)"), (axes[1], "false", 1, "False alarms per panel")):
        for name in ("independent", "network"):
            for tests, fill in ((2000, False), (16000, True)):
                v = []
                for test, case, link, _ in show:
                    d = s[(s.test == test) & (s["case"] == case) & (s.link == link) & (s.method == name) & (s.tests == tests)]
                    v.append(factor * d[column].iloc[0])
                color, marker, _ = LOOK[name]
                ax.scatter(v, y + (0.17 if name == "network" else -0.17), s=22, marker=marker, facecolor=color if fill else "white",
                           edgecolor=color, lw=1, zorder=3, label=f"{methods.NAMES[name].split(', ')[1].capitalize()}, {tests // 1000} s", clip_on=False)
        ax.set_title(title)
        ax.set_yticks(y, [x[3] for x in show])
        ax.tick_params(axis="y", length=0)
        grid(ax, "x")
        for h in y[:-1] - 0.5:
            ax.axhline(h, color=GRID, lw=0.4)
    axes[0].set_xlim(0, 101)
    axes[1].set_xscale("symlog", linthresh=1)
    axes[1].set_xlim(-0.05, 120)
    ticks(axes[1].xaxis, (0, 1, 10, 100))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, columnspacing=1.2, handletextpad=0.3)
    save(fig, "stress")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    curves_figure()
    maps_figure()
    theory_figure()
    stress_figure()
