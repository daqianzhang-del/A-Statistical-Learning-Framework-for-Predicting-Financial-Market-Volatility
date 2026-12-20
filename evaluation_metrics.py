from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm


def qlike(actual: np.ndarray, forecast: np.ndarray) -> float:
    a = np.clip(np.asarray(actual, dtype=float), 1e-12, None)
    f = np.clip(np.asarray(forecast, dtype=float), 1e-12, None)
    return float(np.mean(a / f - np.log(a / f) - 1.0))


def mse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean((np.asarray(actual) - np.asarray(forecast)) ** 2))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))))


def dm_test(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    d = np.asarray(e1, dtype=float) ** 2 - np.asarray(e2, dtype=float) ** 2
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    mean_d = float(np.mean(d))
    d0 = d - mean_d
    lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    var = float(np.mean(d0 * d0))
    for k in range(1, lag + 1):
        gamma = float(np.mean(d0[k:] * d0[:-k]))
        var += 2.0 * (1.0 - k / (lag + 1.0)) * gamma
    if var <= 0:
        return np.nan, np.nan
    stat = mean_d / np.sqrt(var / n)
    p = float(2.0 * (1.0 - norm.cdf(abs(stat))))
    return float(stat), p


def kupiec_p(exceedances: int, n: int, p: float = 0.01) -> float:
    if n <= 0:
        return np.nan
    x = int(exceedances)
    if x == 0:
        lr = -2.0 * n * np.log(1.0 - p)
    elif x == n:
        lr = -2.0 * n * np.log(p)
    else:
        ph = x / n
        lr = -2.0 * (
            (n - x) * np.log(1.0 - p) + x * np.log(p)
            - (n - x) * np.log(1.0 - ph) - x * np.log(ph)
        )
    return float(chi2.sf(max(lr, 0.0), 1))


def _stationary_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    i = 0
    while i < n:
        start = int(rng.integers(0, n))
        length = int(rng.geometric(1.0 / block))
        for j in range(length):
            if i >= n:
                break
            idx[i] = (start + j) % n
            i += 1
    return idx


def mcs(losses: np.ndarray, alpha: float = 0.10, reps: int = 500,
        block: int = 10, seed: int = 20240617) -> list[bool]:
    L = np.asarray(losses, dtype=float)
    T, M = L.shape
    if T < 20 or M == 0:
        return [True] * M
    rng = np.random.default_rng(seed)
    active = list(range(M))
    included = [True] * M
    centered = L - L.mean(axis=0, keepdims=True)
    for _ in range(M - 1):
        if len(active) <= 1:
            break
        sub = centered[:, active]
        boot_means = np.empty((reps, len(active)))
        for b in range(reps):
            idx = _stationary_bootstrap_indices(T, block, rng)
            boot_means[b] = sub[idx].mean(axis=0)
        mean_loss = L[:, active].mean(axis=0)
        best = int(np.argmin(mean_loss))
        diffs = L[:, active] - L[:, [best]]
        dmean = diffs.mean(axis=0)
        dvar = diffs.var(axis=0, ddof=1)
        tstat = dmean / np.sqrt(np.maximum(dvar, 1e-18) / T)
        tstat[best] = 0.0
        boot_best = boot_means - boot_means[:, [best]]
        boot_t = boot_best / np.sqrt(np.maximum(dvar, 1e-18) / T)
        crit = float(np.quantile(np.max(boot_t, axis=1), 1.0 - alpha))
        worst = int(np.argmax(tstat))
        if tstat[worst] > crit:
            included[active[worst]] = False
            active.pop(worst)
        else:
            break
    return included


def annualized_sharpe(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2 or np.std(r, ddof=1) == 0:
        return np.nan
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252.0))
