#  Statistical Learning Framework for Predicting Financial Market Volatility 


 The CSV structure and target alignment have been validated, 
## Repository contents

```text
README.md
requirements.txt
run_reproduction.py
.gitignore
Additional_Files/
├── 1_Data/
│   ├── Raw/
│   │   ├── sp500_daily.csv
│   │   └── ftse100_daily.csv
│   └── Cleaned/
│       ├── coding_scheme_columns.csv
│       ├── model_ready_sp500.csv
│       └── model_ready_ftse100.csv
└── 2_Code/
    ├── coding_scheme.py
    ├── evaluation_metrics.py
    ├── garch_har_models.py
    ├── model_training_backtest.py
    └── model_training_backtest_corrected.py
```

The wrapper creates `Additional_Files/3_Results/` when analyses are run. It excludes generated artifacts and Python cache files from version control by default.

## Data description

The following counts and date ranges :

| File | Rows | Columns | First date | Last date |
|---|---:|---:|---|---|
| `sp500_daily.csv` | 5,803 | 21 | 2000-01-03 | 2023-12-29 |
| `ftse100_daily.csv` | 5,791 | 21 | 2000-01-03 | 2023-12-29 |
| `model_ready_sp500.csv` | 5,491 | 58 | 2001-04-11 | 2023-12-28 |
| `model_ready_ftse100.csv` | 5,479 | 58 | 2001-04-10 | 2023-12-28 |

The column dictionary `coding_scheme_columns.csv` lists 49 model features, one target, five diagnostic variables, two identifiers and one split indicator. The raw-labelled files contain open/high/low/close, volume, a realized-variance column, volatility-index variables, macroeconomic indicators and sentiment-labelled variables.

### Dependent variable

The supplied preprocessing script defines daily realized volatility as the square root of `rv_variance_5min` and predicts the natural logarithm of the next retained observation's realized volatility:

```text
RV_t = sqrt(rv_variance_5min_t)
y_t  = ln(RV_(t+1))
```

The forecast is exponentiated when evaluating performance on the realized-volatility level scale. The column `rv_t_annualized` is the daily level multiplied by sqrt(252). The processed column `rv_t` is standardized; use `rv_t_level` for its unstandardized level. The package does not include intraday observations from which the input five-minute realized variance could be independently reconstructed.

### Predictors

- Historical volatility, returns and moving windows (including 5- and 22-observation averages).
- Implied-volatility, term-structure and option-market-labelled indicators.
- Macroeconomic, economic-policy-uncertainty and oil-return-labelled series.
- Lagged sentiment-labelled variables.
- Three-state regime probabilities, regime indicators and probability changes.
- Interactions, calendar variables and missingness flags.

The `diagnostic`, `id`, `target` and `split` classifications in the coding dictionary are excluded from the model feature matrix. The 49 predictors are explicitly selected by the training module from the dictionary.

### Chronological partitions

| Index | Training (through 2017-12-29) | Validation (2018–2019) | Test (2020–2023) |
|---|---:|---:|---:|
| S&P 500 labelled panel | 4,013 | 473 | 1,005 |
| FTSE 100 labelled panel | 3,997 | 482 | 1,000 |

The actual partition uses end-date cutoffs in the preprocessing code. The supplied model evaluates the combined validation and test rows together, and its "out-of-sample" metrics are therefore not test-only performance.

## Computational workflow

1. **Preprocessing and regime estimation** – `coding_scheme.py`: loads and sorts raw-labelled observations; imputes missing input series; constructs lagged and rolling features; fits a three-state Gaussian HMM with time-varying transition probabilities on training rows; calculates filtered state probabilities; applies rolling winsorization (252 observations, 1st/99th percentiles of past values) and expanding standardization with a lag and a minimum history; assigns partitions.
2. **Econometric benchmarks** – `garch_har_models.py`: GARCH(1,1) via numerical likelihood optimization and linear HAR-RV.
3. **Forecasting models** – `model_training_backtest.py`: global random forest, regime-probability-weighted random forests (RF-RP), state-weighted XGBoost (XGBoost-SA), and ridge stacking of out-of-fold base predictions using five time-series splits with a 63-row gap. Default estimator counts are 800 trees for RF and 400 boosting iterations, with a seed of 20240617. If XGBoost cannot be imported, the supplied module substitutes scikit-learn histogram gradient boosting; that is a different algorithm.
4. **Evaluation** – `evaluation_metrics.py`: MSE, MAE, the supplied QLIKE implementation, Diebold–Mariano squared-error comparison, the supplied bootstrap model-confidence-set implementation, Kupiec unconditional coverage and annualized Sharpe ratio. The training module also computes regime-specific errors and simplified volatility-targeting diagnostics.

## Installation

Python 3.12 was used for the structural verification; install the listed dependencies in an isolated environment.

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```



## Running the workflow

Execute commands from the repository root.

### 1. Validate inputs

```bash
python run_reproduction.py --report Additional_Files/3_Results/input_validation.json
```


### 2. Run a reduced smoke test (not paper results)

```bash
python run_reproduction.py --mode smoke --index sp500
```

The smoke test uses two estimators per model to check execution. It must not be used as research evidence. If the XGBoost dependency is absent, use `--allow-fallback` only to explicitly exercise the different scikit-learn backend.

### 3. Re-run model training and evaluation

```bash
python run_reproduction.py --mode train --index both
```

The wrapper uses the supplied model-ready CSV files and corrected backtest module, and saves newly generated outputs in `Additional_Files/3_Results/reproduction/`. This can take substantial time depending on the machine. A single market can be selected with `--index sp500` or `--index ftse100`. The wrapper refuses an already populated results folder; for a repeat run, add `--outdir path/to/new_folder`.

### 4. Rebuild cleaned data separately

```bash
python run_reproduction.py --mode rebuild
```

This calls the supplied preprocessing module with its default 30 HMM iterations and writes files to `Additional_Files/3_Results/rebuilt_cleaned/`, leaving the supplied cleaned datasets intact. 

### Expected generated outputs

| Output | Description |
|---|---|
| `input_validation.json` | Input diagnostics, software versions and SHA-256 checksums |
| `RUN_TYPE.txt` | Marks a smoke test or full re-run |
| `predictions_sp500.csv` | Date-level predictions, actual targets and regime information (if selected) |
| `predictions_ftse100.csv` | Corresponding FTSE 100 labelled panel predictions (if selected) |
| `table_xx_overall.csv` | Aggregate forecasting metrics across validation and test |
| `table_xiv_by_regime.csv` | Regime-specific forecast metrics |
| `table_xv_economic.csv` | Simplified VaR/coverage and portfolio diagnostics |
| `run_metadata.json` | Run arguments, sample sizes, GARCH fit information and boosting backend |







