"""Test patterns. A 1 means that the element is shifted by half a wavelength during that test."""
import numpy as np


def flip_rates(g, loss_db, weighted=True):
    """How often each element is flipped so that the average field keeps the allowed level.

    With weighted=True weak elements are flipped more often, rate ~ 1/g^2, which gives all
    elements the same information per test. No element is flipped more than half of the time.
    """
    share = (1 - 10 ** (-loss_db / 20)) / 2
    if not weighted:
        return np.full(len(g), share)
    shape = g ** -2.0
    low, high = 0.0, 1 / shape.min()
    for _ in range(80):
        c = (low + high) / 2
        if (g * np.minimum(c * shape, 0.5)).sum() < share:
            low = c
        else:
            high = c
    return np.minimum(c * shape, 0.5)


def random_flips(tests, rates, rng):
    return (rng.random((tests, len(rates)), dtype=np.float32) < rates).astype(np.int8)


def one_by_one(tests, elements):
    """Flip one element, then none, then the next element, and so on."""
    out = np.zeros((tests, elements), np.int8)
    k = np.arange(0, tests, 2)
    out[k, (k // 2) % elements] = 1
    return out


def loss_db(flips, g):
    """Average power given up by a healthy panel, in dB."""
    amplitude = (1 - 2.0 * flips) @ g
    return -10 * np.log10(np.mean(amplitude ** 2))


def information_factor(flips, g):
    """Mean of 1/|y|^2 minus one. It limits the information that any pattern set can give."""
    amplitude = (1 - 2.0 * flips) @ g
    return np.mean(amplitude ** -2.0) - 1
