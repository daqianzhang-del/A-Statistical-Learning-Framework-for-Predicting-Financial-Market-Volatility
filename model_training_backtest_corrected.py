"""Corrected companion copy; source preserved in model_training_backtest.py.
Fixes GARCH coefficient order and out-of-sample forecast alignment only.
Do not equate outputs with manuscript results until independently verified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from evaluation_metrics import (annualized_sharpe, dm_test, kupiec_p, mae, mcs,
                                mse, qlike)
from garch_har_models import fit_garch11, fit_har, garch_next_vol, predict_har

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "1_Data" / "Cleaned"
RAW = ROOT / "1_Data" / "Raw"
RESULTS = ROOT / "3_Results"
SEED = 20240617


def load_features() -> list[str]:
    contract = pd.read_csv(CLEAN / "coding_scheme_columns.csv")
    return contract.loc[contract["classification"] == "keep_as_feature", "column"].tolist()


def load_panel(name: str) -> pd.DataFrame:
    df = pd.read_csv(CLEAN / f"model_ready_{name}.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def raw_returns(name: str) -> pd.Series:
    raw = pd.read_csv(RAW / f"{name}_daily.csv", parse_dates=["date"]).sort_values("date")
    raw["r_next"] = np.log(raw["close"]).diff().shift(-1)
    return raw.set_index("date")["r_next"]


def rf_params(args) -> dict:
    return dict(n_estimators=args.rf_estimators, max_depth=16, min_samples_split=5,
                max_features=1.0, n_jobs=-1, random_state=SEED)


def fit_rf_rp(X: np.ndarray, y: np.ndarray, P: np.ndarray, params: dict) -> dict:
    global_model = RandomForestRegressor(**params).fit(X, y)
    models = {}
    for k in range(3):
        mask = P[:, k] > 0.6
        if int(mask.sum()) >= 100:
            models[k] = RandomForestRegressor(**params).fit(X[mask], y[mask])
    return {"global": global_model, "states": models}


def predict_rf_rp(fitted: dict, X: np.ndarray, P: np.ndarray) -> np.ndarray:
    preds = {k: (fitted["states"].get(k, fitted["global"])).predict(X) for k in range(3)}
    out = np.zeros(len(X), dtype=float)
    for k in range(3):
        out += P[:, k] * preds[k]
    return out


def xgb_weights(P: np.ndarray, dP3: np.ndarray) -> np.ndarray:
    return 1.0 + 2.5 * np.maximum(P[:, 2], np.maximum(dP3, 0.0))


def fit_xgb(X: np.ndarray, y: np.ndarray, w: np.ndarray, args) -> object:
    if HAS_XGB:
        model = XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=1.0,
            n_estimators=args.xgb_estimators, learning_rate=0.05, max_depth=8,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
            min_child_weight=8, random_state=SEED, n_jobs=-1,
        )
        model.fit(X, y, sample_weight=w, verbose=False)
        return model
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=args.xgb_estimators,
        learning_rate=0.05, max_depth=8, min_samples_leaf=8,
        l2_regularization=1.0, random_state=SEED, early_stopping=False,
    )
    model.fit(X, y, sample_weight=w)
    return model


def build_stack(train: pd.DataFrame, Xtr: np.ndarray, ytr: np.ndarray,
                Ptr: np.ndarray, features: list[str], args) -> tuple[Ridge, dict]:
    dP3tr = train["delta_p_high"].to_numpy(float)
    oof_rf = np.full(len(train), np.nan)
    oof_xgb = np.full(len(train), np.nan)
    splitter = TimeSeriesSplit(n_splits=5, gap=63)
    for fold, (itr, iva) in enumerate(splitter.split(Xtr)):
        rf = fit_rf_rp(Xtr[itr], ytr[itr], Ptr[itr], rf_params(args))
        oof_rf[iva] = predict_rf_rp(rf, Xtr[iva], Ptr[iva])
        xg = fit_xgb(Xtr[itr], ytr[itr],
                     xgb_weights(Ptr[itr], dP3tr[itr]), args)
        oof_xgb[iva] = xg.predict(Xtr[iva])
        print(f"  OOF fold {fold + 1}: {len(itr)} train / {len(iva)} validation")
    covered = np.isfinite(oof_rf) & np.isfinite(oof_xgb)
    meta_tr = np.column_stack([
        oof_rf[covered], oof_xgb[covered],
        oof_rf[covered] * Ptr[covered, 2], oof_xgb[covered] * Ptr[covered, 2],
        Ptr[covered, 2], dP3tr[covered],
    ])
    meta = Ridge(alpha=0.1).fit(meta_tr, ytr[covered])
    return meta, {"covered": int(covered.sum()), "full_train": int(len(train))}


def meta_matrix(rf: np.ndarray, xg: np.ndarray, P: np.ndarray,
                dP3: np.ndarray) -> np.ndarray:
    return np.column_stack([rf, xg, rf * P[:, 2], xg * P[:, 2], P[:, 2], dP3])


def garch_component(name: str, panel: pd.DataFrame, train_mask: np.ndarray,
                    oos_mask: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    raw = pd.read_csv(RAW / f"{name}_daily.csv", parse_dates=["date"]).sort_values("date")
    raw["r_t"] = np.log(raw["close"]).diff().fillna(0.0)
    params = fit_garch11(raw.loc[raw["date"] <= panel.loc[train_mask, "date"].max(), "r_t"].to_numpy())
    raw["gvol_next"] = garch_next_vol(raw["r_t"].to_numpy(), params)
    gmap = raw.set_index("date")["gvol_next"]
    g_pred = panel["date"].map(gmap).to_numpy(float)
    actual = np.exp(y)
    # np.polyfit returns slope, intercept (not intercept, slope).
    b, a = np.polyfit(g_pred[train_mask], actual[train_mask], 1)
    level = np.clip(a + b * g_pred, 1e-8, None)
    log_pred = np.log(level)
    info = {"omega": params["omega"], "alpha": params["alpha"],
            "beta": params["beta"], "persistence": params["alpha"] + params["beta"],
            "nll": params["nll"], "converged": params["converged"],
            "calibration_a": float(a), "calibration_b": float(b)}
    return log_pred[oos_mask], info


def evaluate(index_name: str, panel: pd.DataFrame, features: list[str],
             preds: dict[str, np.ndarray], oos: pd.DataFrame,
             r_next: pd.Series, garch_info: dict, args) -> dict:
    y_log = oos["y_t"].to_numpy(float)
    y_level = np.exp(y_log)
    names = list(preds)
    loss = np.column_stack([(y_level - np.exp(preds[m])) ** 2 for m in names])
    included = mcs(loss)
    garch_err = preds["GARCH"] - y_log
    overall = []
    regime_rows = []
    econ_rows = []
    for j, model in enumerate(names):
        log_forecast = preds[model]
        level_forecast = np.exp(log_forecast)
        err = y_log - log_forecast
        dm_p = np.nan if model == "GARCH" else dm_test(err, garch_err)[1]
        overall.append({
            "index_name": index_name, "model": model,
            "MSE_x1e4": mse(y_level, level_forecast) * 1e4,
            "MAE_x1e4": mae(y_level, level_forecast) * 1e4,
            "QLIKE": qlike(y_level, level_forecast),
            "DM_p_vs_GARCH": dm_p,
            "MCS_included_90": bool(included[j]),
            "MSE_log": mse(y_log, log_forecast),
            "MAE_log": mae(y_log, log_forecast),
        })
        regime = oos["regime"].to_numpy(int)
        row = {"index_name": index_name, "model": model,
               "MSE_all_x1e4": mse(y_level, level_forecast) * 1e4}
        for k, label in [(1, "low"), (2, "med"), (3, "high")]:
            m = regime == k
            row[f"MSE_{label}_x1e4"] = mse(y_level[m], level_forecast[m]) * 1e4 if m.any() else np.nan
        m = regime == 3
        row["QLIKE_high"] = qlike(y_level[m], level_forecast[m]) if m.any() else np.nan
        row["DM_p_vs_GARCH"] = dm_p
        regime_rows.append(row)

        mask = np.isfinite(r_next.to_numpy(float))
        rr = r_next.to_numpy(float)[mask]
        sig = level_forecast[mask]
        var99 = -2.326347874 * sig
        exceed = int(np.sum(rr < var99))
        sigma_ann = sig * np.sqrt(252.0)
        w = np.minimum(1.0, 3.0 * (0.12 ** 2) / np.maximum(sigma_ann ** 2, 1e-18))
        port = w * rr
        econ_rows.append({
            "index_name": index_name, "model": model,
            "n_days": int(mask.sum()),
            "VaR99_exceedances": exceed,
            "VaR99_rate": float(exceed / max(mask.sum(), 1)),
            "Kupiec_p": kupiec_p(exceed, int(mask.sum()), 0.01),
            "Ann_Sharpe": annualized_sharpe(port),
            "Turnover_pct": float(np.mean(np.abs(np.diff(w))) * 100.0),
        })
    return {"overall": overall, "regime": regime_rows, "economic": econ_rows,
            "garch": garch_info, "mcs_included": {n: bool(included[i]) for i, n in enumerate(names)}}


def run_index(name: str, features: list[str], args) -> tuple[dict, pd.DataFrame]:
    print(f"\n=== {name} ===")
    panel = load_panel(name)
    train_mask = (panel["split"] == "train").to_numpy()
    oos_mask = (panel["split"].isin(["val", "test"])).to_numpy()
    train = panel.loc[train_mask].reset_index(drop=True)
    oos = panel.loc[oos_mask].reset_index(drop=True)
    Xtr = train[features].to_numpy(float)
    ytr = train["y_t"].to_numpy(float)
    Ptr = train[["p_low", "p_med", "p_high"]].to_numpy(float)
    dP3tr = train["delta_p_high"].to_numpy(float)
    Xoo = oos[features].to_numpy(float)
    Poo = oos[["p_low", "p_med", "p_high"]].to_numpy(float)
    dP3oo = oos["delta_p_high"].to_numpy(float)
    print(f"train={len(train)} oos={len(oos)} features={len(features)}")

    print("  RF-RP / XGBoost OOF stacking")
    meta, meta_info = build_stack(train, Xtr, ytr, Ptr, features, args)

    print("  final RF-RP")
    rf_final = fit_rf_rp(Xtr, ytr, Ptr, rf_params(args))
    rf_oos = predict_rf_rp(rf_final, Xoo, Poo)
    print("  global RF benchmark")
    rf_global = RandomForestRegressor(**rf_params(args)).fit(Xtr, ytr)
    rf_global_oos = rf_global.predict(Xoo)
    print("  final XGBoost-SA")
    xg_final = fit_xgb(Xtr, ytr, xgb_weights(Ptr, dP3tr), args)
    xg_oos = xg_final.predict(Xoo)
    print("  stack")
    stack_oos = meta.predict(meta_matrix(rf_oos, xg_oos, Poo, dP3oo))
    print("  HAR-RV")
    har = fit_har(train[["rv_d", "rv_w", "rv_m"]].to_numpy(float), ytr)
    har_oos = predict_har(har, oos[["rv_d", "rv_w", "rv_m"]].to_numpy(float))
    print("  GARCH(1,1)")
    garch_oos, garch_info = garch_component(
        name, panel, train_mask, oos_mask, panel["y_t"].to_numpy(float))

    preds = {"GARCH": garch_oos, "HAR-RV": har_oos, "RF (Global)": rf_global_oos,
             "RF-RP": rf_oos, "XGBoost-SA": xg_oos, "Stack (Ours)": stack_oos}
    rr = raw_returns(name)
    oos = oos.copy()
    oos["r_next"] = oos["date"].map(rr)
    res = evaluate(name, panel, features, preds, oos, oos["r_next"],
                   garch_info, args)
    res["meta_info"] = meta_info
    res["rows"] = {"train": int(len(train)), "oos": int(len(oos)),
                   "features": int(len(features))}
    res["xgb_backend"] = "xgboost" if HAS_XGB else "sklearn_hist_absolute_error"
    pred_df = oos[["date", "regime", "p_high", "y_t", "rv_t_level", "r_next"]].copy()
    for m, p in preds.items():
        pred_df[f"pred_{m}"] = np.exp(p)
        pred_df[f"logpred_{m}"] = p
    return res, pred_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf-estimators", type=int, default=800)
    ap.add_argument("--xgb-estimators", type=int, default=400)
    ap.add_argument("--index", choices=["sp500", "ftse100", "both"], default="both")
    ap.add_argument("--outdir", default=str(RESULTS))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    features = load_features()
    names = ["sp500", "ftse100"] if args.index == "both" else [args.index]
    all_overall, all_regime, all_econ, meta = [], [], [], {}
    for name in names:
        res, pred = run_index(name, features, args)
        all_overall += res["overall"]
        all_regime += res["regime"]
        all_econ += res["economic"]
        meta[name] = {k: res[k] for k in ("garch", "meta_info", "rows", "xgb_backend")}
        pred.to_csv(outdir / f"predictions_{name}.csv", index=False, float_format="%.10g")
    pd.DataFrame(all_overall).to_csv(outdir / "table_xx_overall.csv", index=False, float_format="%.6f")
    pd.DataFrame(all_regime).to_csv(outdir / "table_xiv_by_regime.csv", index=False, float_format="%.6f")
    pd.DataFrame(all_econ).to_csv(outdir / "table_xv_economic.csv", index=False, float_format="%.6f")
    with open(outdir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "indices": meta}, f, indent=2, default=str)
    print("\n=== OVERALL ===")
    cols = ["index_name", "model", "MSE_x1e4", "MAE_x1e4", "QLIKE",
            "DM_p_vs_GARCH", "MCS_included_90"]
    print(pd.DataFrame(all_overall)[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== ECONOMIC ===")
    print(pd.DataFrame(all_econ)[["index_name", "model", "VaR99_exceedances",
                                  "Kupiec_p", "Ann_Sharpe", "Turnover_pct"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
