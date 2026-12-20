#!/usr/bin/env python3
"""Validate and run the supplied volatility forecasting workflow.

The original analysis modules and CSVs are preserved; modeling uses a separately
identified corrected copy by default. This wrapper is new and
does not establish that the files generated any particular manuscript result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Additional_Files" / "1_Data"
CODE = ROOT / "Additional_Files" / "2_Code"
RESULTS = ROOT / "Additional_Files" / "3_Results"
MARKETS = ("sp500", "ftse100")
RAW_COLS = {
    "date", "open", "high", "low", "close", "adj_close", "volume",
    "rv_variance_5min", "vix", "vix3m", "vix_futures_1m", "put_call_ratio",
    "term_spread", "credit_spread", "cpi_surprise", "unemp_change", "epu",
    "oil_log_return", "ravenpack_sentiment", "twitter_fear_greed",
    "google_trends_recession",
}
MODULES = (
    "coding_scheme.py", "evaluation_metrics.py",
    "garch_har_models.py", "model_training_backtest.py",
    "model_training_backtest_corrected.py",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def validate() -> dict:
    """Check structure, chronology, missingness, target and regime alignment."""
    contract_path = DATA / "Cleaned" / "coding_scheme_columns.csv"
    contract = pd.read_csv(contract_path)
    require(set(contract.columns) == {"column", "type", "classification"},
            "Unexpected coding dictionary schema")
    require(not contract["column"].duplicated().any(), "Duplicate dictionary columns")
    columns = contract["column"].tolist()
    features = contract.loc[
        contract["classification"].eq("keep_as_feature"), "column"
    ].tolist()
    require(len(columns) == 58 and len(features) == 49, "Unexpected contract size")
    require(contract.loc[contract.classification.eq("target"), "column"].tolist()
            == ["y_t"], "Unexpected target")
    require("y_t" not in features and "split" not in features, "Target/split leakage")
    rows = {}
    files = [contract_path] + [CODE / fn for fn in MODULES]
    for name in MARKETS:
        raw_path = DATA / "Raw" / f"{name}_daily.csv"
        clean_path = DATA / "Cleaned" / f"model_ready_{name}.csv"
        files.extend([raw_path, clean_path])
        raw = pd.read_csv(raw_path, parse_dates=["date"])
        clean = pd.read_csv(clean_path, parse_dates=["date"])
        require(set(raw.columns) == RAW_COLS, f"{name}: raw columns differ")
        require(clean.columns.tolist() == columns, f"{name}: clean columns differ")
        for label, frame in (("raw", raw), ("cleaned", clean)):
            require(frame["date"].notna().all(), f"{name}: {label} invalid dates")
            require(frame["date"].is_monotonic_increasing, f"{name}: {label} unsorted")
            require(not frame["date"].duplicated().any(), f"{name}: {label} duplicate dates")
        require(np.isfinite(raw["close"]).all() and (raw["close"] > 0).all(),
                f"{name}: nonpositive or nonfinite prices")
        require(np.isfinite(raw["rv_variance_5min"]).all()
                and (raw["rv_variance_5min"] > 0).all(),
                f"{name}: invalid raw variance")
        require(clean["index_name"].eq(name).all(), f"{name}: wrong index labels")
        require(np.isfinite(clean[features + ["y_t"]].to_numpy(float)).all(),
                f"{name}: missing or nonfinite feature/target")
        expected_split = np.select(
            [clean.date <= pd.Timestamp("2017-12-29"),
             clean.date <= pd.Timestamp("2019-12-31")],
            ["train", "val"], default="test")
        require(np.array_equal(clean["split"].to_numpy(), expected_split),
                f"{name}: split does not match chronological cutoffs")
        p = clean[["p_low", "p_med", "p_high"]].to_numpy(float)
        require(np.all((p >= 0) & (p <= 1)), f"{name}: probability outside [0,1]")
        require(np.allclose(p.sum(axis=1), 1.0, atol=1e-8, rtol=0),
                f"{name}: probabilities do not sum to 1")
        require(np.array_equal(p.argmax(axis=1) + 1, clean["regime"]),
                f"{name}: regime and max probability disagree")
        target_map = pd.Series(
            np.log(np.sqrt(raw["rv_variance_5min"].clip(lower=1e-12)).shift(-1)).to_numpy(),
            index=raw["date"],
        )
        expected = clean["date"].map(target_map).to_numpy(float)
        require(np.isfinite(expected).all(), f"{name}: no matched next-row target")
        delta = np.abs(clean["y_t"].to_numpy(float) - expected)
        require(np.allclose(clean["y_t"], expected, atol=1e-7, rtol=0),
                f"{name}: target not consistent with next-row raw variance")
        split_counts = {
            split: int(clean["split"].eq(split).sum())
            for split in ("train", "val", "test")
        }
        require(all(split_counts.values()), f"{name}: empty split")
        rows[name] = {
            "raw_rows": len(raw), "raw_columns": len(raw.columns),
            "raw_date_range": [str(raw.date.min().date()), str(raw.date.max().date())],
            "cleaned_rows": len(clean), "cleaned_columns": len(clean.columns),
            "cleaned_date_range": [str(clean.date.min().date()), str(clean.date.max().date())],
            "raw_missing_cells": int(raw.isna().sum().sum()),
            "cleaned_missing_cells": int(clean.isna().sum().sum()),
            "split_counts": split_counts,
            "max_probability_sum_error": float(np.max(np.abs(p.sum(axis=1) - 1))),
            "max_target_alignment_error": float(delta.max()),
            "pre_2006_nonmissing_twitter_labelled_observations": int(
                raw.loc[raw.date < pd.Timestamp("2006-01-01"), "twitter_fear_greed"].notna().sum()
            ),
        }
    return {
        "status": "structural checks passed",
        "data_provenance": "not verified; structural consistency is not provenance",
        "feature_count": len(features), "markets": rows, "software": versions(),
        "sha256": {str(f.relative_to(ROOT)): sha256(f) for f in files},
    }


def run_module(name: str, args: list[str]) -> None:
    command = [sys.executable, str(CODE / name), *args]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def output_folder(path: str | None, default: Path) -> Path:
    folder = Path(path).resolve() if path else default
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Output directory is not empty: {folder}. Choose a new --outdir.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("validate", "smoke", "train", "rebuild"),
                    default="validate")
    ap.add_argument("--index", choices=("sp500", "ftse100", "both"), default="both")
    ap.add_argument("--outdir", help="New or empty destination for generated outputs.")
    ap.add_argument("--report", help="Write JSON structural validation report to this path.")
    ap.add_argument("--rf-estimators", type=int, default=800)
    ap.add_argument("--xgb-estimators", type=int, default=400)
    ap.add_argument("--hmm-iter", type=int, default=30)
    ap.add_argument("--original", action="store_true",
                    help="Run the preserved original backtest; known alignment error is expected.")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="Permit the source code's sklearn fallback if XGBoost is missing.")
    args = ap.parse_args()
    try:
        report = validate()
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        if args.report:
            path = Path(args.report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        if args.mode == "validate":
            return 0
        if args.mode == "rebuild":
            folder = output_folder(args.outdir, RESULTS / "rebuilt_cleaned")
            require(args.hmm_iter > 0, "HMM iteration count must be positive")
            if args.index != "both":
                raise ValueError("Rebuild runs both markets; use --index both.")
            run_module("coding_scheme.py", ["--outdir", str(folder),
                                            "--hmm-iter", str(args.hmm_iter)])
            print("Rebuilt files are separate; supplied cleaned data were not replaced.")
            return 0
        if report["software"]["xgboost"] == "not installed" and not args.allow_fallback:
            raise ValueError("XGBoost is not installed. Install requirements.txt or explicitly "
                             "use --allow-fallback for a non-identical alternative run.")
        folder = output_folder(args.outdir, RESULTS / ("smoke_test" if args.mode == "smoke" else "reproduction"))
        rf = 2 if args.mode == "smoke" else args.rf_estimators
        xgb = 2 if args.mode == "smoke" else args.xgb_estimators
        require(rf > 0 and xgb > 0, "Estimator counts must be positive")
        (folder / "input_validation.json").write_text(text + "\n", encoding="utf-8")
        (folder / "RUN_TYPE.txt").write_text(
            ("SMOKE TEST: reduced estimators; do not treat outputs as manuscript results.\n"
             if args.mode == "smoke" else
             "RE-RUN: compare with manuscript and resolve provenance and methodology issues.\n"),
            encoding="utf-8"
        )
        module = "model_training_backtest.py" if args.original else "model_training_backtest_corrected.py"
        (folder / "BACKTEST_MODULE.txt").write_text(module + "\n", encoding="utf-8")
        run_module(module, ["--index", args.index,
                    "--rf-estimators", str(rf), "--xgb-estimators", str(xgb),
                    "--outdir", str(folder)])
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Workflow stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
