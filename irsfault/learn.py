"""Neural network that reads the evidence map and gives the chance that each element is broken.

The network never sees fading. It learns only what fault maps look like: single elements, rows,
columns and blocks. Its training data are drawn at random, so it needs no data from the site.
Its input is the log likelihood ratio of each element and how much information stands behind it.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import panel

FILE = Path(__file__).parent.parent / "results/fault_net.pt"
SHARES = (0.0, 0.10)   # share of broken elements in training


class Block(nn.Module):
    """Local 3x3 context plus the average of the whole row and the whole column."""

    def __init__(self, width):
        super().__init__()
        self.near = nn.Conv2d(width, width, 3, padding=1)
        self.line = nn.Conv2d(3 * width, width, 1)
        self.norm = nn.GroupNorm(4, width)
        self.out = nn.Conv2d(width, width, 1)

    def forward(self, x):
        y = torch.relu(self.near(x))
        row = y.mean(3, keepdim=True).expand_as(y)
        column = y.mean(2, keepdim=True).expand_as(y)
        return x + self.out(torch.relu(self.norm(self.line(torch.cat([y, row, column], 1)))))


class FaultNet(nn.Module):
    """Output logit = evidence against the element + learned prior from its surroundings."""

    def __init__(self, width=24, depth=4):
        super().__init__()
        self.start = nn.Conv2d(4, width, 1)
        self.body = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.end = nn.Conv2d(width, 1, 1)

    def forward(self, llr, info):
        level = torch.log10(info)
        x = torch.stack([torch.tanh(llr / 2), torch.tanh(llr / 10), llr / torch.sqrt(info + 1), level / 2], 1)
        return self.end(self.body(self.start(x)))[:, 0] - llr


def draw(batch, side, rng, kinds=panel.KINDS):
    """Random fault maps with random measurement quality."""
    n = side * side
    health = np.ones((batch, n))
    for i in range(batch):
        for _ in range(rng.integers(1, 3)):
            share = rng.uniform(*SHARES) / 1.5
            if share * n >= 1:
                health[i] *= panel.break_elements(side, rng.choice(kinds), rng, share)[0]
    # information per element: common level, plus differences between elements
    info = 10 ** (rng.uniform(-0.5, 3, (batch, 1)) + rng.normal(0, 1, (batch, n)) * rng.uniform(0, 0.25, (batch, 1)))
    noise = rng.normal(size=(batch, n))
    heavy = rng.random((batch, n)) < 0.02
    noise[heavy] *= 2
    llr = info * (health + noise / np.sqrt(info) - 0.5)
    shape = (batch, side, side)
    return [torch.tensor(a.reshape(shape), dtype=torch.float32) for a in (llr, info, 1 - health)]


def broken_probability(net, llr, info):
    side = int(np.sqrt(len(llr)))
    with torch.no_grad():
        out = net(*[torch.tensor(np.asarray(a).reshape(1, side, side), dtype=torch.float32) for a in (llr, info)])
    return torch.sigmoid(out).numpy().ravel()


def independent_probability(llr, share=0.04):
    """The same evidence without any knowledge of what fault maps look like."""
    z = -llr + np.log(share / (1 - share))
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def load(path=FILE):
    net = FaultNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()
