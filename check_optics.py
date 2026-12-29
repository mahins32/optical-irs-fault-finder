"""Check the simple panel model against full diffraction, computed with the TorchOptics library.

A laser with a small collimator lights the panel from 500 m. Each tile corrects tilt and phase, and
the light travels another 500 m to an equal collimator. Every number is compared with the model
used in the rest of the project: a sum over tiles with weights from the Gaussian beams.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torchoptics import Field

from irsfault import panel

WAVELENGTH, DISTANCE, PITCH, TILE, SIDE = 1550e-9, 500.0, 14e-3, 13e-3, 16
STEP, SIZE = 0.5e-3, 640


def main():
    torch.set_num_threads(4)
    x = (torch.arange(SIZE, dtype=torch.double) - (SIZE - 1) / 2) * STEP
    X, Y = torch.meshgrid(x, x, indexing="ij")
    half = SIDE * PITCH / 2
    spot = np.sqrt(2) * half                        # beam radius on the panel
    waist = WAVELENGTH * DISTANCE / (np.pi * spot)  # beam radius at the collimator
    # Collimator plane: a finer grid, because the beam is only a few millimetres wide there
    n0, d0 = 128, waist / 10
    x0 = (torch.arange(n0, dtype=torch.double) - (n0 - 1) / 2) * d0
    X0, Y0 = torch.meshgrid(x0, x0, indexing="ij")
    mode = torch.exp(-(X0 ** 2 + Y0 ** 2) / waist ** 2)
    mode = (mode / torch.sqrt((mode ** 2).sum() * d0 ** 2)).to(torch.cdouble)
    laser = Field(mode, wavelength=WAVELENGTH, z=0, spacing=d0)
    arriving = laser.propagate((SIZE, SIZE), DISTANCE, spacing=STEP, propagation_method="DIM").data

    # Tiles: index of each sample, gaps between tiles reflect nothing
    pos = (X + half) / PITCH, (Y + half) / PITCH
    row, col = (torch.floor(p).long() for p in pos)
    inside = (row >= 0) & (row < SIDE) & (col >= 0) & (col < SIDE)
    inside &= ((pos[0] - row - 0.5).abs() * PITCH < TILE / 2) & ((pos[1] - col - 0.5).abs() * PITCH < TILE / 2)
    tile = torch.where(inside, row * SIDE + col, 0)
    cx, cy = (row + 0.5) * PITCH - half, (col + 0.5) * PITCH - half
    k = 2 * np.pi / WAVELENGTH
    # Tilt and height of every tile cancel the curvature of both beams at the tile centre
    curve = k / DISTANCE
    tilt = -curve * (cx * (X - cx) + cy * (Y - cy)) * 2 - curve * (cx ** 2 + cy ** 2)
    mirror = torch.exp(1j * tilt) * inside

    def received(command):
        """Complex fiber signal for one complex reflection value per tile."""
        value = torch.as_tensor(command, dtype=torch.cdouble)[tile]
        out = Field(arriving * mirror * value, wavelength=WAVELENGTH, z=0, spacing=STEP)
        end = out.propagate((n0, n0), DISTANCE, spacing=d0, propagation_method="DIM").data
        return complex((end * mode.conj()).sum() * d0 ** 2)

    rng = np.random.default_rng(1)
    full = received(np.ones(SIDE ** 2))
    g = panel.weights(SIDE, 1.0, (TILE / PITCH) ** 2)
    simple, exact, single = [], [], []
    for kind in panel.KINDS * 8:
        h, r = panel.break_elements(SIDE, kind, rng, share=0.06)
        s = 1 - 2.0 * (rng.random(SIDE ** 2) < 0.05)
        exact.append(received(s * h + r) / full)
        simple.append(panel.field((s < 0).astype(int)[None], g, h, r)[0])
    for n in rng.choice(SIDE ** 2, 16, replace=False):
        one = np.zeros(SIDE ** 2)
        one[n] = 1
        single.append(abs(received(one) / full) / g[n])
    exact, simple = np.array(exact), np.array(simple)
    error = np.abs(np.abs(exact) ** 2 - np.abs(simple) ** 2) / np.abs(exact) ** 2
    out = {"collimator_waist_mm": waist * 1e3, "beam_radius_on_panel_mm": spot * 1e3,
           "link_efficiency_db": 10 * np.log10(abs(full) ** 2),
           "power_error_db_rms": float(np.sqrt(np.mean((10 * np.log10(np.abs(exact / simple) ** 2)) ** 2))),
           "power_error_percent_max": float(100 * error.max()),
           "weight_ratio_min": float(min(single)), "weight_ratio_max": float(max(single)), "cases": len(exact)}
    print(json.dumps(out, indent=1))
    Path("results").mkdir(exist_ok=True)
    Path("results/optics_check.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed("results/optics_check.npz", exact=exact, simple=simple)


if __name__ == "__main__":
    main()
