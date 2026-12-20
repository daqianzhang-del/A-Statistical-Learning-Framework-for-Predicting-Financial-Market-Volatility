from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression


def _garch_variance(r: np.ndarray, omega: float, alpha: float, beta: float,
                    h0: float) -> np.ndarray:
    h = np.empty(len(r), dtype=float)
    h[0] = max(h0, 1e-12)
    for t in range(1, len(r)):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
        if h[t] < 1e-12:
            h[t] = 1e-12
    return h


def fit_garch11(r: np.ndarray) -> dict:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    h0 = float(np.var(r[: min(250, len(r))], ddof=0))
    if not np.isfinite(h0) or h0 <= 0:
        h0 = 1e-6

    def nll(p):
        omega, alpha, beta = p
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        h = _garch_variance(r, omega, alpha, beta, h0)
        start = min(20, len(r) - 1)
        hh = h[start:]
        rr = r[start:]
        return float(0.5 * np.sum(np.log(2.0 * np.pi * hh) + rr * rr / hh))

    x0 = np.array([max(h0 * 0.05, 1e-8), 0.08, 0.90])
    bounds = [(1e-10, 1e-2), (0.0, 0.5), (0.0, 0.998)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-12})
    omega, alpha, beta = [float(v) for v in res.x]
    if alpha + beta >= 0.999 or omega <= 0:
        alpha, beta = 0.08, 0.90
        omega = max(h0 * (1.0 - alpha - beta), 1e-10)
    return {"omega": omega, "alpha": alpha, "beta": beta,
            "h0": h0, "nll": float(res.fun), "converged": bool(res.success)}


def garch_next_vol(r: np.ndarray, params: dict) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    h = _garch_variance(r, params["omega"], params["alpha"], params["beta"],
                        params["h0"])
    nxt = np.empty(len(r), dtype=float)
    for t in range(len(r)):
        nxt[t] = params["omega"] + params["alpha"] * r[t] ** 2 + params["beta"] * h[t]
    return np.sqrt(np.maximum(nxt, 1e-12))


def fit_har(features: np.ndarray, y: np.ndarray) -> LinearRegression:
    model = LinearRegression()
    model.fit(features, y)
    return model


def predict_har(model: LinearRegression, features: np.ndarray) -> np.ndarray:
    return model.predict(features)
