"""Estimate the health of every element from the received power.

Model of one test:  log power = fading + log |sum of signed contributions + broken part|^2
The fading is unknown and correlated in time. The broken part is one complex number,
because broken elements do not follow the commands.
"""
import numpy as np

TRUST = 0.8


def whitening_filter(x, order=12):
    """Autoregressive prediction-error filter whose coefficients sum to zero.

    The zero sum removes the unknown average level of the received power.
    """
    x = x - x.mean()
    n = len(x)
    c = np.array([x[:n - k] @ x[k:] / n for k in range(order + 1)])
    lag = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    R = c[lag] + 1e-6 * c[0] * np.eye(order)
    one = np.ones(order)
    a, b = np.linalg.solve(R, c[1:]), np.linalg.solve(R, one)
    return np.concatenate([[1.0], -(a + b * (1 - a.sum()) / b.sum())])


def _filter(x, taps):
    """Moving sum along the first axis, without the start where samples are missing."""
    order = len(taps) - 1
    out = taps[0] * x[order:]
    for k in range(1, order + 1):
        out += taps[k] * x[order - k:len(x) - k]
    return out


def _robust_weights(e, taps, leverage, window=151):
    """Weights for noise whose strength changes with time and that has heavy tails.

    The local noise level follows a Student t model with 4 degrees of freedom. The last lines
    rescale the weights so that they add up to the information of a robust (M) estimator,
    E[psi']^2 / Var[psi]. Neighbouring tests share samples through the filter, so the variance
    includes the correlation of psi over the length of the filter.

    `leverage` is the share of each residual that the fit has already absorbed. Without it, a
    calm stretch that is fitted too well looks even calmer in the next round, gets more weight,
    and pulls the whole solution away.
    """
    ones = np.ones(window)
    count = np.convolve(1 - leverage, ones, "same")
    square = e * e + 1e-14
    level = np.convolve(square, ones, "same") / count
    for _ in range(4):
        level = np.convolve(square * 5 / (4 + square / level), ones, "same") / count
    u2 = square / level
    weight = 5 / (4 + u2) / level
    slope = 5 * (4 - u2) / (4 + u2) ** 2 / level
    psi = weight * e
    variance = psi @ psi
    for k in range(1, len(taps)):
        variance += 2 * (psi[:-k] @ psi[k:]) * (taps[:-k] @ taps[k:]) / (taps @ taps)
    variance = max(variance, 0.05 * psi @ psi) / len(e)
    information = slope.mean() ** 2 / variance * (1 - leverage.mean())
    return weight * information / weight.mean()


def fit(log_power, flips, g, whiten="adaptive", block=2000, spread=0.5, rounds=12, tolerance=1e-3, memory=None):
    """Returns (health estimate, covariance). Healthy elements are near 1, broken ones near 0.

    whiten: "adaptive" learns the filter from the data, "difference" subtracts the previous
    test. The record is cut into blocks of about `block` tests, each with its own filter and
    noise level, because the air can change from calm to rough within seconds.
    `memory` is an empty dict that keeps the solution, so that a later call with more tests of
    the same panel starts from it.
    """
    n, tests = len(g), len(log_power)
    A = ((1 - 2.0 * flips) * g).astype(np.float32)   # single precision is enough here and faster
    cuts = np.linspace(0, tests, max(1, round(tests / block)) + 1).astype(int)
    known = bool(memory)
    # bi2 is the squared imaginary part of the broken field, br its real part
    h, br, bi2 = memory["state"] if known else (np.ones(n), 0.0, 1e-3)
    prior = np.concatenate([np.full(n, spread ** -2), [1.0, 1.0]])
    leverage = [0.0 * r for r in np.split(log_power, cuts[1:-1])]
    for step in range(rounds):
        a = A @ h.astype(np.float32) + br
        p = a * a + bi2
        r = log_power - np.log(p)
        parts = []
        H, b = np.zeros((n + 2, n + 2)), np.zeros(n + 2)
        for low, high, taken in zip(cuts[:-1], cuts[1:], leverage):
            s = slice(low, high)
            learned = whiten == "adaptive" and (step > 0 or known)
            taps = whitening_filter(r[s]) if learned else np.array([1.0, -1.0])
            slope = 2 * a[s] / p[s]
            J = np.concatenate([A[s] * slope[:, None], slope[:, None], (1 / p[s])[:, None]], 1, dtype=np.float32)
            e, W = _filter(r[s], taps), _filter(J, taps)
            root = np.sqrt(_robust_weights(e, taps, taken[len(taken) - len(e):])).astype(np.float32)
            W *= root[:, None]
            parts.append(W)
            H += W.T @ W
            b += W.T @ (root * e).astype(np.float32)
        b -= prior * np.concatenate([h - 1, [br, bi2]])
        P = H + np.diag(prior)
        # The common scale of h and of the broken field cannot be seen. Pin it: most elements work.
        ok = np.abs(h - np.median(h)) < 0.4
        pin = np.concatenate([g * ok / (g * ok).sum(), [0, 0]])
        P += 1e8 * np.outer(pin, pin)
        b -= 1e8 * pin * (pin[:n] @ h - 1)
        inverse = np.linalg.inv(P)
        leverage = [np.minimum(np.sum((W @ inverse.astype(np.float32)) * W, 1), 0.9) for W in parts]
        d = inverse @ b
        if bi2 + d[n + 1] < 0:   # a square cannot be negative: keep it at zero and solve again
            d = np.append(np.linalg.solve(P[:-1, :-1], b[:-1] + P[:-1, -1] * bi2), -bi2)
        d *= min(1, 0.7 / np.abs(d[:n]).max())
        h, br, bi2 = h + d[:n], br + d[n], max(bi2 + d[n + 1], 0)
        if np.abs(d[:n]).max() < tolerance and (step > 1 or (known and step > 0)):
            break
    if memory is not None:
        memory["state"] = h, br, bi2
    return h, inverse[:n, :n]


def evidence(h, covariance, spread=0.5, trust=TRUST):
    """Takes the prior of `fit` out again.

    On the tuning part of the records the real errors were a little larger than the reported
    ones, so the information is multiplied by `trust` (see tune.py).

    Returns (log likelihood ratio of working against broken, information) per element.
    """
    prior = spread ** -2
    precision = 1 / np.diag(covariance)
    info = np.maximum(precision - prior, 1e-6)
    mean = (precision * h - prior) / info
    info = trust * info
    return info * (mean - 0.5), info


def one_by_one_evidence(log_power, elements, g):
    """Classic test: compare the power with one element flipped with the power just after it."""
    pairs = len(log_power) // 2
    diff = log_power[0:2 * pairs:2] - log_power[1:2 * pairs:2]
    rounds = pairs // elements
    if rounds < 2:
        return np.zeros(elements), np.full(elements, 1e-6)
    d = diff[:rounds * elements].reshape(rounds, elements)
    expected = 2 * np.log(1 - 2 * g)
    noise = np.median(np.abs(d - np.median(d, 0))) / 0.6745
    info = rounds * expected ** 2 / noise ** 2
    return info * (np.median(d, 0) / expected - 0.5) * 2 / np.pi, info * 2 / np.pi


def lasso(log_power, flips, g, penalty, steps=300):
    """Sparse recovery of the missing contributions, as used for radio surfaces.

    The logarithm is linearised around a healthy panel and only the average is removed.
    """
    A = (1 - 2.0 * flips) * g
    a = A.sum(1)
    J = -(2 / a)[:, None] * A
    y = log_power - np.log(a * a)
    y, J = y - y.mean(), J - J.mean(0)
    scale = np.linalg.norm(J, axis=0)
    Q = J / scale
    G, c = Q.T @ Q, Q.T @ y
    sigma = np.median(np.abs(y)) / 0.6745
    limit = penalty * sigma * np.sqrt(2 * np.log(len(g)))
    step = 1 / np.linalg.eigvalsh(G)[-1]
    x = z = np.zeros(len(g))
    t = 1.0
    for _ in range(steps):
        new = z + step * (c - G @ z)
        new = np.sign(new) * np.maximum(np.abs(new) - step * limit, 0)
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z, x, t = new + (t - 1) / t2 * (new - x), new, t2
    return x / scale   # about 1 for a broken element
