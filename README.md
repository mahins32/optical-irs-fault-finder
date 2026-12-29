<div align="center">

# Broken Mirror Finder for Optical IRS

**Finds stuck and dead mirrors of an optical reflecting surface while the laser link keeps carrying data**

![Python](https://img.shields.io/badge/python-3.11%2B-257de0) ![PyTorch](https://img.shields.io/badge/fault%20network-PyTorch-d9601a) ![Fading](https://img.shields.io/badge/fading-5%20measured%20links-1b8a6b) ![License](https://img.shields.io/badge/code-MIT-666666)

[Report (PDF)](report/irs_fault_finder_report.pdf) · [Word](report/irs_fault_finder_report.docx) · [Results](results/) · [Quick start](#quick-start)

</div>

An optical intelligent reflecting surface (IRS) steers a laser beam around a building with hundreds of small mirrors. When some of them break, the link only gets weaker, and nobody can see which ones failed. This project finds them from the received power alone, through real turbulence, without switching the link off.

![System model: link over the panel, half-wave flips, diagnosis chain, flip rates, network training](figures/system_model.png)

## The idea

1. **Flip.** In every millisecond a few mirrors move by a quarter of a wavelength, which reverses the sign of their light. The link gives up 0.5 dB for this and keeps running.
2. **Listen.** A working mirror changes the power a little. A broken one does not. Both are hidden under much stronger turbulence.
3. **Fit.** The estimator learns how the air moves from the same readings, filters it out, and gives every mirror a score with an honest error bar. It never needs the phase of the light.
4. **Recognise.** A small neural network knows what faults look like (single mirrors, whole driver lines, local damage) and turns weak scores into a clear fault map. It was trained on random maps only.

The [report](report/irs_fault_finder_report.pdf) also proves a limit for **any** set of test patterns:

```
test time  >=  z² · σ² · Σ(1/g) / Λ
```

Here `σ` is the unpredictable part of the fading, `g` the light share of each mirror and `Λ` the link power given up. Half the price needs twice the time, and twice as many mirrors need four times as long.

## Main results

300 simulated panels of 256 mirrors, fading from five measured records, 0.5 dB of link power given up. A perfect map judges all 256 mirrors correctly.

| Method | Faults found after 2 s | Perfect maps after 4 s |
| --- | --- | --- |
| One mirror at a time | 39% | 9% |
| Sparse recovery (LASSO) | 28% | 8% |
| Our estimator with a simple difference filter | 74% | 73% |
| Our estimator, learned filter, no network | 91% | 89% |
| **Full method with fault network** | **97%** | **98%** |

![Broken mirrors found over the test time on five measured records](figures/curves.png)

- **It knows when it is done.** The method stopped by itself on all 300 panels, typically after 0.4 to 1.9 s, and 296 of the 300 maps had no error.
- **Close to the limit.** In white noise its squared error is 9% to 23% above the smallest value that the limit allows.
- **Handles surprises.** Moving air across the panel, fault shapes that the network never saw, 30% broken mirrors and a shifted beam did not break it.
- **What went wrong.** A beam 20% narrower than believed causes about three false alarms per panel, and more time does not remove them. The weighted flip rates helped less than the theory suggests (89% instead of 86% perfect maps after 4 s).

![Two example panels: true faults and the maps after 1 and 4 seconds](figures/maps.png)

## Quick start

```bash
git clone https://github.com/mahins32/optical-irs-fault-finder.git
cd optical-irs-fault-finder
pip install -r requirements.txt

python -m pytest                      # 28 tests, about 15 seconds
python run_experiments.py --quick     # 15 panels, about a minute
python run_experiments.py             # main experiment, about 30 minutes on 4 cores
python run_stress.py                  # stress tests, about 20 minutes
python summarize.py                   # tables
python make_figures.py                # figures
```

No GPU is needed. Use `--jobs 1` on a small laptop. An interrupted run continues where it stopped. The trained network is included. `python train.py` trains it again in about 10 minutes.

Try it on one panel:

```python
import numpy as np
from irsfault import estimate, fading, learn, panel, patterns

rng = np.random.default_rng(0)
g = panel.weights(16)                                          # light share of 16 x 16 mirrors
health, stuck = panel.break_elements(16, "line", rng)          # a failed row or column
flips = patterns.random_flips(4000, patterns.flip_rates(g, 0.5), rng)      # 4 s of tests, 0.5 dB
air = fading.cut(fading.load("chamber heat"), 4000, rng)       # measured turbulence
power = air + np.log(abs(panel.field(flips, g, health, stuck)) ** 2)

score, information = estimate.evidence(*estimate.fit(power, flips, g))
broken = learn.broken_probability(learn.load(), score, information) > 0.5
print("correct mirrors:", (broken == (health == 0)).sum(), "of 256")
```

## Repository

| Path | Contents |
| --- | --- |
| `irsfault/panel.py` | Panel model: light shares, fault types, received field |
| `irsfault/patterns.py` | Test patterns and flip rates for a given link loss |
| `irsfault/estimate.py` | Power-only estimator with learned whitening filter, and the baselines |
| `irsfault/learn.py`, `train.py` | Fault network and its training |
| `irsfault/fading.py` | Measured fading and simulated phase screens |
| `check_optics.py` | Panel model against full diffraction ([TorchOptics](https://arxiv.org/abs/2411.18591)) |
| `check_theory.py` | The limit against many kinds of patterns |
| `check_repair.py` | How much power comes back after a diagnosis |
| `tune.py` | The two free constants, chosen on separate data |
| `results/runs.csv`, `results/stress.csv` | One line per panel, method and test time |
| `figures/system_model.drawio` | Editable diagram, opens in [draw.io](https://app.diagrams.net) |

## Data

The mirrors are simulated and the fading is measured. The records come from three public datasets under CC BY 4.0 ([details and credits](data/README.md)). They were recorded on direct links, because no public record of an optical IRS exists that we know of.

## Limits

- No real panel has been tested. Until then the results are a prediction.
- One detector finds which mirrors are broken, not whether each is stuck or dead. The report proves this.
- The method assumes that most mirrors work and that the light share of each mirror is roughly known.
- Power-only fault finding exists for radio surfaces in a quiet test room ([Zhang et al., 2025](https://doi.org/10.1109/TVT.2024.3524597)). To our knowledge, doing it on an optical surface, through measured turbulence and with the link in service, is new.

## Author

Saiful Mahin, undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh.

Earlier projects in this series: [Safe Power Floors for Laser Links](https://github.com/mahins32/fso-safe-power-floor) and [Pricing the Risk of Loss](https://github.com/mahins32/fso-risk-controlled-modulation).

## Citation

```bibtex
@techreport{mahin2026brokenmirrors,
  author = {Saiful Mahin},
  title  = {Finding Broken Mirrors in an Optical IRS While the Link Keeps Running},
  year   = {2026},
  month  = {December},
  type   = {Technical report},
  url    = {https://github.com/mahins32/optical-irs-fault-finder}
}
```

Code is released under the [MIT License](LICENSE). The recordings keep their CC BY 4.0 licence. Built with the help of Claude (Anthropic).
