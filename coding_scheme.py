from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

TRAIN_START = pd.Timestamp("2000-01-03")
TRAIN_END = pd.Timestamp("2017-12-29")
VAL_START = pd.Timestamp("2018-01-02")
VAL_END = pd.Timestamp("2019-12-31")
TEST_START = pd.Timestamp("2020-01-02")
TEST_END = pd.Timestamp("2023-12-29")

WINSOR_WINDOW = 252
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99
STANDARDIZE_MIN = 252
HMM_K = 3
HMM_ITER = 30
HMM_TOL = 1e-5
HMM_L2 = 0.01

CRISIS_WINDOWS = [
    ("dotcom", "2001-01-01", "2002-12-31"),
    ("gfc", "2008-09-01", "2009-04-30"),
    ("euro", "2011-06-01", "2011-12-31"),
    ("covid", "2020-01-15", "2020-04-30"),
    ("inflation_bank", "2022-01-01", "2023-12-29"),
]

def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _first_existing(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if n in df.columns:
            return _numeric(df, n)
    return None


def _impute_group(s: pd.Series, policy: str) -> pd.Series:
    x = s.copy().astype(float)
    if policy == "rv":
        x = x.ffill(limit=3)
    elif policy == "vix":
        x = x.ffill(limit=3)
    elif policy == "macro":
        x = x.ffill(limit=5)
    elif policy == "sentiment":
        return x.fillna(0.0)
    else:
        x = x.ffill(limit=3)
    med = x.expanding(min_periods=1).median()
    x = x.fillna(med)
    return x.fillna(0.0)


def _winsorize_series(s: pd.Series) -> pd.Series:
    lo = s.rolling(WINSOR_WINDOW, min_periods=WINSOR_WINDOW).quantile(WINSOR_LOWER).shift(1)
    hi = s.rolling(WINSOR_WINDOW, min_periods=WINSOR_WINDOW).quantile(WINSOR_UPPER).shift(1)
    clipped = s.clip(lower=lo, upper=hi, axis=0)
    return clipped.where(lo.notna() & hi.notna(), s)


def _standardize_series(s: pd.Series) -> pd.Series:
    mu = s.expanding(STANDARDIZE_MIN).mean().shift(1)
    sd = s.expanding(STANDARDIZE_MIN).std(ddof=0).shift(1)
    z = (s - mu) / sd.replace(0.0, np.nan)
    z = z.where(sd.notna(), np.nan)
    z = z.mask(sd.notna() & (sd <= 0), 0.0)
    return z


def _entropy(p: np.ndarray) -> np.ndarray:
    pp = np.clip(p, 1e-12, 1.0)
    return -np.sum(pp * np.log(pp), axis=1)


def _log_gaussian(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    n, d = X.shape
    K = means.shape[0]
    out = np.empty((n, K))
    for k in range(K):
        v = np.maximum(variances[k], 1e-8)
        out[:, k] = -0.5 * (
            np.sum((X - means[k]) ** 2 / v, axis=1) + np.sum(np.log(2.0 * np.pi * v))
        )
    return out


def _transition_log_probs(Z: np.ndarray, theta: np.ndarray, pi: np.ndarray) -> np.ndarray:
    logits = np.einsum("td,jdk->tjk", Z, theta)
    logp = logits - logsumexp(logits, axis=2, keepdims=True)
    logp[0] = np.log(np.maximum(pi, 1e-12))[None, :]
    return logp


def _forward_backward(logB: np.ndarray, logP: np.ndarray, pi: np.ndarray):
    n, K = logB.shape
    la = np.empty((n, K))
    la[0] = np.log(np.maximum(pi, 1e-12)) + logB[0]
    for t in range(1, n):
        la[t] = logB[t] + logsumexp(la[t - 1][:, None] + logP[t], axis=0)
    ll = float(logsumexp(la[-1]))
    lb = np.zeros((n, K))
    for t in range(n - 2, -1, -1):
        lb[t] = logsumexp(logP[t + 1] + logB[t + 1][None, :] + lb[t + 1][None, :], axis=1)
    gamma = np.exp(la + lb - ll)
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
    logxi = la[:-1, :, None] + logP[1:] + logB[1:, None, :] + lb[1:, None, :] - ll
    xi = np.exp(logxi)
    xi /= np.maximum(xi.sum(axis=(1, 2), keepdims=True), 1e-300)
    return ll, gamma, xi


def _forward_filter(logB: np.ndarray, logP: np.ndarray, pi: np.ndarray) -> np.ndarray:
    n, K = logB.shape
    la = np.empty((n, K))
    la[0] = np.log(np.maximum(pi, 1e-12)) + logB[0]
    for t in range(1, n):
        la[t] = logB[t] + logsumexp(la[t - 1][:, None] + logP[t], axis=0)
    la -= logsumexp(la, axis=1, keepdims=True)
    return np.exp(la)


def _fit_transition(theta_j: np.ndarray, Z: np.ndarray, R: np.ndarray, l2: float) -> np.ndarray:
    w = R.sum(axis=1)
    total = w.sum()
    if total < 1e-8:
        return np.zeros_like(theta_j)
    P = R / np.maximum(w[:, None], 1e-12)
    d1, K = theta_j.shape
    reg = np.ones((d1, 1))
    reg[0] = 0.0

    def obj(flat):
        th = flat.reshape(d1, K)
        logits = Z @ th
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -np.sum(w[:, None] * P * logp) / total + 0.5 * l2 * np.sum((th * reg) ** 2)
        probs = np.exp(logp)
        grad = Z.T @ (w[:, None] * (probs - P)) / total + l2 * reg * th
        return loss, grad.ravel()

    res = minimize(
        obj, theta_j.ravel(), jac=True, method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-10, "gtol": 1e-7},
    )
    return res.x.reshape(d1, K)


def fit_hmm_tvtp(X: np.ndarray, Z: np.ndarray, K: int = 3, n_iter: int = HMM_ITER,
                 tol: float = HMM_TOL, l2: float = HMM_L2, seed: int = 20240617):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    rv = X[:, 1]
    q1, q2 = np.quantile(rv, [1 / 3, 2 / 3])
    hard = np.where(rv <= q1, 0, np.where(rv <= q2, 1, 2))
    gamma = np.full((n, K), 0.01)
    gamma[np.arange(n), hard] += 0.9
    gamma /= gamma.sum(axis=1, keepdims=True)
    pi = gamma.mean(axis=0)
    means = np.array([np.average(X, axis=0, weights=gamma[:, k]) for k in range(K)])
    variances = np.array([
        np.average((X - means[k]) ** 2, axis=0, weights=gamma[:, k]) + 1e-3
        for k in range(K)
    ])
    theta = np.zeros((K, Z.shape[1], K))
    hist = []
    ll_prev = -np.inf
    for it in range(n_iter):
        logB = _log_gaussian(X, means, variances)
        logP = _transition_log_probs(Z, theta, pi)
        ll, gamma, xi = _forward_backward(logB, logP, pi)
        hist.append(ll)
        weights = gamma.sum(axis=0) + 1e-12
        means = (gamma.T @ X) / weights[:, None]
        variances = np.empty_like(means)
        for k in range(K):
            variances[k] = (
                gamma[:, k][:, None] * (X - means[k]) ** 2
            ).sum(axis=0) / weights[k] + 1e-4
        pi = gamma[0] / gamma[0].sum()
        for j in range(K):
            theta[j] = _fit_transition(theta[j], Z[1:], xi[:, j, :], l2)
        if it > 4 and (ll - ll_prev) < tol * max(1.0, abs(ll_prev)):
            break
        ll_prev = ll
    logB = _log_gaussian(X, means, variances)
    logP = _transition_log_probs(Z, theta, pi)
    ll, gamma, _ = _forward_backward(logB, logP, pi)
    return dict(means=means, variances=variances, theta=theta, pi=pi,
                loglik=ll, n_iter=it + 1, hist=hist)


def add_regime_features(df: pd.DataFrame, hmm_iter: int) -> pd.DataFrame:
    out = df.copy()
    Xraw = out[["log_return", "rv_t", "vix"]].astype(float).copy()
    Zraw = pd.DataFrame({
        "term_spread_lag1": out["term_spread_raw"].shift(1),
        "epu_lag1": out["epu_raw"].shift(1),
        "twitter_fear_greed_lag1": out["twitter_fear_greed"].shift(1),
    }, index=out.index)
    train = (out["date"] >= TRAIN_START) & (out["date"] <= TRAIN_END)
    if train.sum() < 250:
        raise RuntimeError("not enough training observations for HMM")

    Xmu = Xraw.loc[train].mean()
    Xsd = Xraw.loc[train].std(ddof=0).replace(0, 1.0)
    X = (Xraw.fillna(Xmu) - Xmu) / Xsd

    Zmu = Zraw.loc[train].mean()
    Zsd = Zraw.loc[train].std(ddof=0).replace(0, 1.0)
    Z = ((Zraw.fillna(Zmu) - Zmu) / Zsd).fillna(0.0)
    Za = np.column_stack([np.ones(len(out)), Z.to_numpy(float)])

    params = fit_hmm_tvtp(
        X.loc[train].to_numpy(float), Za[train.to_numpy()], K=HMM_K,
        n_iter=hmm_iter, seed=20240617,
    )
    order = np.argsort(params["means"][:, 1])
    params["means"] = params["means"][order]
    params["variances"] = params["variances"][order]
    params["pi"] = params["pi"][order]
    params["theta"] = params["theta"][order][:, :, order]

    logB = _log_gaussian(X.to_numpy(float), params["means"], params["variances"])
    logP = _transition_log_probs(Za, params["theta"], params["pi"])
    p = _forward_filter(logB, logP, params["pi"])
    p = p / p.sum(axis=1, keepdims=True)
    out["p_low"] = p[:, 0]
    out["p_med"] = p[:, 1]
    out["p_high"] = p[:, 2]
    out["dominant_state"] = p.argmax(axis=1).astype(int)
    out["regime"] = out["dominant_state"] + 1
    out["delta_p_high"] = np.r_[0.0, np.diff(p[:, 2])]
    out["regime_dummy_low"] = (out["dominant_state"] == 0).astype(int)
    out["regime_dummy_med"] = (out["dominant_state"] == 1).astype(int)
    out["regime_dummy_high"] = (out["dominant_state"] == 2).astype(int)
    out["regime_entropy"] = _entropy(p)
    print(f"    HMM-TVTP: {params['n_iter']} EM iterations, loglik={params['loglik']:.2f}, "
          f"state RV means={params['means'][:, 1].round(3).tolist()}")
    return out


def load_daily(path: Path, index_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df = df[(df["date"] >= TRAIN_START) & (df["date"] <= TEST_END)].copy()
    df["index_name"] = index_name

    rv = _first_existing(df, ["rv_t"])
    if rv is None:
        var = _first_existing(df, ["rv_variance_5min", "rv_5min", "realized_variance"])
        if var is None:
            raise ValueError(f"{path.name}: need rv_t or rv_variance_5min")
        rv = np.sqrt(var.clip(lower=1e-12))
    df["rv_t"] = rv
    close = _first_existing(df, ["close", "adj_close", "Adj Close"])
    if close is None:
        raise ValueError(f"{path.name}: need close")
    df["close"] = close
    lr = _first_existing(df, ["log_return", "r_t"])
    df["log_return"] = lr if lr is not None else np.log(df["close"]).diff().fillna(0.0)
    vix = _first_existing(df, ["vix", "VIX"])
    if vix is None:
        raise ValueError(f"{path.name}: need vix")
    df["vix"] = vix
    df["vix3m"] = _numeric(df, "vix3m")
    df["vix_futures_1m"] = _numeric(df, "vix_futures_1m")
    df["put_call_ratio"] = _numeric(df, "put_call_ratio")

    term = _first_existing(df, ["term_spread", "term_spread_raw"])
    if term is None:
        term = _numeric(df, "dgs10") - _numeric(df, "dgs2")
    df["term_spread_raw"] = term
    credit = _first_existing(df, ["credit_spread", "baa10y"])
    df["credit_spread_raw"] = credit
    cpi = _first_existing(df, ["cpi_surprise"])
    if cpi is None:
        cpi = _numeric(df, "cpi_yoy") - _numeric(df, "cpi_expected_yoy")
    df["cpi_surprise_raw"] = cpi
    unemp = _first_existing(df, ["unemp_change"])
    if unemp is None:
        unemp = _numeric(df, "unrate").diff()
    df["unemp_change_raw"] = unemp
    df["epu_raw"] = _first_existing(df, ["epu", "EPU"])
    df["oil_log_return_raw"] = _first_existing(df, ["oil_log_return", "wti_ret"])
    for src, dest in [
        ("ravenpack_sentiment", "ravenpack_sentiment"),
        ("twitter_fear_greed", "twitter_fear_greed"),
        ("google_trends_recession", "google_trends_recession"),
        ("put_call_ratio", "put_call_ratio"),
    ]:
        df[dest] = _first_existing(df, [src])

    tg = df["twitter_fear_greed"].astype(float)
    tg_max = tg.dropna().max()
    if pd.notna(tg_max) and tg_max > 1.5:
        df["twitter_fear_greed"] = tg / 100.0

    df["missing_flag_rv"] = df["rv_t"].isna().astype(int)
    df["missing_flag_vix"] = df[["vix", "vix3m", "vix_futures_1m"]].isna().any(axis=1).astype(int)
    df["missing_flag_macro"] = df[[
        "term_spread_raw", "credit_spread_raw", "cpi_surprise_raw",
        "unemp_change_raw", "epu_raw", "oil_log_return_raw",
    ]].isna().any(axis=1).astype(int)
    df["missing_flag_sentiment"] = df[[
        "ravenpack_sentiment", "twitter_fear_greed",
        "google_trends_recession", "put_call_ratio",
    ]].isna().any(axis=1).astype(int)

    df["rv_t"] = _impute_group(df["rv_t"], "rv")
    for c in ["vix", "vix3m", "vix_futures_1m", "put_call_ratio"]:
        df[c] = _impute_group(df[c], "vix" if c != "put_call_ratio" else "sentiment")
    for c in ["term_spread_raw", "credit_spread_raw", "cpi_surprise_raw",
              "unemp_change_raw", "epu_raw", "oil_log_return_raw"]:
        df[c] = _impute_group(df[c], "macro")
    for c in ["ravenpack_sentiment", "twitter_fear_greed",
              "google_trends_recession"]:
        df[c] = _impute_group(df[c], "sentiment")
    df["log_return"] = df["log_return"].fillna(0.0)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["date"] = df["date"].values
    f["index_name"] = df["index_name"].values

    f["log_return"] = df["log_return"]
    f["rv_t"] = df["rv_t"]
    f["rv_lag1"] = df["rv_t"].shift(1)
    f["rv_lag5"] = df["rv_t"].shift(5)
    f["rv_mean5"] = df["rv_t"].rolling(5).mean()
    f["rv_mean22"] = df["rv_t"].rolling(22).mean()
    f["rv_std22"] = df["rv_t"].rolling(22).std(ddof=0)
    f["log_rv"] = np.log(df["rv_t"].clip(lower=1e-12))
    f["rv_change"] = df["rv_t"] - df["rv_t"].shift(1)

    f["rv_d"] = df["rv_t"]
    f["rv_w"] = df["rv_t"].rolling(5).mean()
    f["rv_m"] = df["rv_t"].rolling(22).mean()

    f["vix"] = df["vix"]
    f["vix_chg_1w"] = df["vix"] - df["vix"].shift(5)
    f["vix_term_slope"] = df["vix3m"] - df["vix"]
    f["vix_futures_spread"] = df["vix_futures_1m"] - df["vix3m"]
    f["vix_percentile_252"] = df["vix"].rolling(252, min_periods=60).rank(pct=True)

    f["term_spread"] = df["term_spread_raw"].shift(1)
    f["credit_spread"] = df["credit_spread_raw"].shift(1)
    f["cpi_surprise"] = df["cpi_surprise_raw"].shift(1)
    f["unemp_change"] = df["unemp_change_raw"].shift(1)
    f["epu"] = df["epu_raw"].shift(1)
    f["oil_log_return"] = df["oil_log_return_raw"].shift(1)
    epu = f["epu"]
    epu_mu = epu.rolling(252, min_periods=60).mean()
    epu_sd = epu.rolling(252, min_periods=60).std(ddof=0).replace(0, np.nan)
    f["epu_zscore_252"] = ((epu - epu_mu) / epu_sd).fillna(0.0)

    f["ravenpack_sentiment_lag1"] = df["ravenpack_sentiment"].shift(1)
    f["twitter_fear_greed_lag1"] = df["twitter_fear_greed"].shift(1)
    f["google_trends_recession_lag1"] = df["google_trends_recession"].shift(1)
    f["put_call_ratio_lag1"] = df["put_call_ratio"].shift(1)

    for c in ["p_low", "p_med", "p_high", "delta_p_high", "dominant_state",
              "regime", "regime_dummy_low", "regime_dummy_med",
              "regime_dummy_high", "regime_entropy"]:
        f[c] = df[c]

    f["p_high_x_twitter_fear_greed_lag1"] = f["p_high"] * f["twitter_fear_greed_lag1"]
    f["p_high_x_epu_zscore_252"] = f["p_high"] * f["epu_zscore_252"]
    f["p_low_x_rv_mean22"] = f["p_low"] * f["rv_mean22"]
    f["regime_dummy_high_x_vix"] = f["regime_dummy_high"] * f["vix"]

    f["day_of_week"] = df["date"].dt.dayofweek
    f["month"] = df["date"].dt.month
    f["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    f["y_t"] = np.log(df["rv_t"].shift(-1).clip(lower=1e-12))
    f["rv_t_annualized"] = df["rv_t"] * np.sqrt(252.0)
    f["rv_t_level"] = df["rv_t"]
    f["vix_level"] = df["vix"]
    f["crisis_flag"] = "none"
    for name, a, b in CRISIS_WINDOWS:
        m = (df["date"] >= pd.Timestamp(a)) & (df["date"] <= pd.Timestamp(b))
        f.loc[m.values, "crisis_flag"] = name
    f["crisis_binary"] = (f["crisis_flag"] != "none").astype(int)
    for c in ["missing_flag_rv", "missing_flag_vix", "missing_flag_macro",
              "missing_flag_sentiment"]:
        f[c] = df[c].astype(int)
    return f


GROUP_A = ["log_return", "rv_t", "rv_lag1", "rv_lag5", "rv_mean5", "rv_mean22",
           "rv_std22", "log_rv", "rv_change"]
GROUP_B = ["rv_d", "rv_w", "rv_m"]
GROUP_C = ["vix", "vix_chg_1w", "vix_term_slope", "vix_futures_spread",
           "vix_percentile_252"]
GROUP_D = ["term_spread", "credit_spread", "cpi_surprise", "unemp_change",
           "epu", "oil_log_return", "epu_zscore_252"]
GROUP_E = ["ravenpack_sentiment_lag1", "twitter_fear_greed_lag1",
           "google_trends_recession_lag1", "put_call_ratio_lag1"]
GROUP_F = ["regime", "p_low", "p_med", "p_high", "delta_p_high", "dominant_state",
           "regime_dummy_low", "regime_dummy_med", "regime_dummy_high",
           "regime_entropy"]
GROUP_G = ["p_high_x_twitter_fear_greed_lag1", "p_high_x_epu_zscore_252",
           "p_low_x_rv_mean22", "regime_dummy_high_x_vix"]
GROUP_H = ["day_of_week", "month", "is_month_end"]
MISSING_FLAGS = ["missing_flag_rv", "missing_flag_vix", "missing_flag_macro",
                 "missing_flag_sentiment"]

PREPROCESS = GROUP_A + GROUP_B + GROUP_C + GROUP_D + GROUP_E
def final_column_order() -> list[str]:
    return ([
        "date", "index_name", "y_t",
        "rv_t_annualized", "rv_t_level", "vix_level",
        "crisis_flag", "crisis_binary",
        "regime", "p_low", "p_med", "p_high", "delta_p_high",
        "dominant_state", "regime_dummy_low", "regime_dummy_med",
        "regime_dummy_high", "regime_entropy",
        *GROUP_A, *GROUP_B, *GROUP_C, *GROUP_D, *GROUP_E,
        *GROUP_G, *GROUP_H, *MISSING_FLAGS, "split",
    ])


TYPE_MAP = {
    "date": "id (date)",
    "index_name": "id (categorical)",
    "y_t": "target (continuous)",
    "rv_t_annualized": "diagnostic (continuous)",
    "rv_t_level": "diagnostic (continuous)",
    "vix_level": "diagnostic (continuous)",
    "crisis_flag": "diagnostic (categorical)",
    "crisis_binary": "diagnostic (binary)",
    "regime": "categorical (1/2/3)",
    "p_low": "probability",
    "p_med": "probability",
    "p_high": "probability",
    "delta_p_high": "probability change",
    "dominant_state": "categorical (0/1/2)",
    "regime_dummy_low": "binary",
    "regime_dummy_med": "binary",
    "regime_dummy_high": "binary",
    "regime_entropy": "continuous",
    "vix_percentile_252": "continuous (bounded [0,1])",
    "epu_zscore_252": "continuous (rolling z-score)",
    "day_of_week": "categorical (0-4)",
    "month": "categorical (1-12)",
    "is_month_end": "binary",
    "split": "split",
}
for c in GROUP_A + GROUP_B + GROUP_C + GROUP_D + GROUP_E + GROUP_G:
    TYPE_MAP.setdefault(c, "continuous")
for c in MISSING_FLAGS:
    TYPE_MAP[c] = "binary"
for c in ["rv_t", "vix"]:
    TYPE_MAP[c] = "continuous (standardised feature)"


def classification(col: str) -> str:
    if col in ("date", "index_name"):
        return "id"
    if col == "split":
        return "split"
    if col == "y_t":
        return "target"
    if col in ("rv_t_annualized", "rv_t_level", "vix_level", "crisis_flag", "crisis_binary"):
        return "diagnostic"
    return "keep_as_feature"


def preprocess(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy()
    for c in PREPROCESS:
        if c not in out.columns:
            out[c] = 0.0
        out[c] = _winsorize_series(out[c].astype(float))
        out[c] = _standardize_series(out[c])

    out["p_high_x_twitter_fear_greed_lag1"] = out["p_high"] * out["twitter_fear_greed_lag1"]
    out["p_high_x_epu_zscore_252"] = out["p_high"] * out["epu_zscore_252"]
    out["p_low_x_rv_mean22"] = out["p_low"] * out["rv_mean22"]
    out["regime_dummy_high_x_vix"] = out["regime_dummy_high"] * out["vix"]

    out["split"] = np.select(
        [out["date"] <= TRAIN_END, out["date"] <= VAL_END],
        ["train", "val"], default="test",
    )
    out = out[out["date"].between(TRAIN_START, TEST_END)].copy()
    out = out[out["y_t"].notna()].copy()
    out = out[out["date"] <= TEST_END].copy()

    feature_cols = [c for c in final_column_order() if classification(c) == "keep_as_feature"]
    before = len(out)
    out = out.dropna(subset=feature_cols).reset_index(drop=True)
    dropped = before - len(out)
    if dropped:
        print(f"    dropped {dropped} burn-in/target rows; first model-ready date="
              f"{out['date'].min().date()}")
    remaining = out[feature_cols].isna().sum()
    if remaining.sum() > 0:
        raise RuntimeError("feature NaNs remain after preprocessing:\n" + str(remaining[remaining > 0]))
    return out


def validate_and_report(df: pd.DataFrame, name: str, outdir: Path) -> None:
    feature_cols = [c for c in final_column_order() if classification(c) == "keep_as_feature"]
    print(f"\n=== {name}: shape {df.shape[0]} rows x {df.shape[1]} columns ===")
    print(f"features: {len(feature_cols)}; NaNs in features: {int(df[feature_cols].isna().sum().sum())}")
    print("\nCOLUMN AUDIT (type | classification | NaNs)")
    for c in final_column_order():
        print(f"  {c:44s} {TYPE_MAP.get(c, 'continuous'):36s} "
              f"{classification(c):16s} n_missing={int(df[c].isna().sum())}")

    psum = df[["p_low", "p_med", "p_high"]].sum(axis=1)
    assert np.allclose(psum, 1.0, atol=1e-8), "p_low+p_med+p_high != 1"
    assert df["y_t"].notna().all(), "y_t contains NaN"
    assert df[feature_cols].notna().all().all(), "feature columns contain NaN"

    corrs = {}
    for c in feature_cols:
        x = df[c].astype(float)
        if x.nunique() <= 1:
            continue
        r = np.corrcoef(x, df["y_t"])[0, 1]
        if np.isfinite(r):
            corrs[c] = r
    ranked = sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)
    print("\nTop 10 |corr(feature, y_t)|")
    for c, r in ranked[:10]:
        print(f"  {c:44s} {r:+.4f}")
    worst = max(abs(r) for _, r in ranked) if ranked else 0.0
    print(f"Max |corr| = {worst:.4f} (must be <= 0.99)")
    assert worst <= 0.99, f"leakage screen failed: max |corr|={worst:.4f}"

    print("\nRegime distribution by split (regime 1=low, 2=med, 3=high)")
    tab = pd.crosstab(df["split"], df["regime"], margins=True)
    print(tab.to_string())
    print("\nSplit counts:")
    print(df["split"].value_counts().to_string())


def run_one(in_path: Path, name: str, outdir: Path, hmm_iter: int) -> pd.DataFrame:
    print(f"\n=== Building {name} from {in_path} ===")
    df = load_daily(in_path, name)
    print(f"  loaded {len(df)} raw rows, {df['date'].min().date()}..{df['date'].max().date()}")
    df = add_regime_features(df, hmm_iter)
    f = build_features(df)
    out = preprocess(f)

    cols = final_column_order()
    out = out[cols].copy()
    out.to_csv(outdir / f"model_ready_{name.lower()}.csv", index=False, float_format="%.10g")
    print(f"  wrote {outdir / f'model_ready_{name.lower()}.csv'}")
    return out


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp500", default=str(here.parent / "1_Data" / "Raw" / "sp500_daily.csv"))
    ap.add_argument("--ftse100", default=str(here.parent / "1_Data" / "Raw" / "ftse100_daily.csv"))
    ap.add_argument("--outdir", default=str(here.parent / "1_Data" / "Cleaned"))
    ap.add_argument("--hmm-iter", type=int, default=HMM_ITER)
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    contract = pd.DataFrame({
        "column": final_column_order(),
        "type": [TYPE_MAP.get(c, "continuous") for c in final_column_order()],
        "classification": [classification(c) for c in final_column_order()],
    })
    contract.to_csv(outdir / "coding_scheme_columns.csv", index=False)

    sp = run_one(Path(args.sp500), "sp500", outdir, args.hmm_iter)
    ft = run_one(Path(args.ftse100), "ftse100", outdir, args.hmm_iter)

    print("\n" + "=" * 78)
    validate_and_report(sp, "model_ready_sp500", outdir)
    validate_and_report(ft, "model_ready_ftse100", outdir)
    print("\nValidation summary")
    print(f"  sp500:   {sp.shape[0]} rows x {sp.shape[1]} cols; all feature NaNs zero; p sums = 1")
    print(f"  ftse100: {ft.shape[0]} rows x {ft.shape[1]} cols; all feature NaNs zero; p sums = 1")
    print("  leakage screen: max |corr(feature, y_t)| <= 0.99  [PASS]")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
