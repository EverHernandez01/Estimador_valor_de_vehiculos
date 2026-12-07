#!/usr/bin/env python3
"""Phase 4: evaluate the selected MLP on test and compare it with LightGBM.

Run from the project root:
    python src/evaluate.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    MIN_PRICE_COP,
    RANDOM_STATE,
    blend_linear,
    inverse_target_transform,
)
from src.model import FasecoldaMLP  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

REPORT_PATH = OUTPUTS_DIR / "04_evaluation_report.txt"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
TOP10_PATH = OUTPUTS_DIR / "top10_errors.csv"
PRED_PLOT_PATH = FIGURES_DIR / "pred_vs_actual.png"
RESID_PLOT_PATH = FIGURES_DIR / "residuals.png"
LGBM_MODEL_PATH = MODELS_DIR / "lightgbm_model.txt"
LGBM_L1_MODEL_PATH = MODELS_DIR / "lightgbm_l1_model.txt"
ENSEMBLE_CONFIG_PATH = MODELS_DIR / "ensemble_config.json"

LINE_WIDTH = 98
# LightGBM fits log1p(precio_millones), like the MLP, so both optimise relative error.
LGBM_TARGET_TRANSFORM = "log1p"
# Ensemble weight grid (step 0.05) for NN, LightGBM log1p and LightGBM L1.
# Weights are chosen on validation MAE and sum to 1.
ENSEMBLE_WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
# The L1 model needs many trees (~7,000 on the reference split); keep headroom.
LGBM_L1_MAX_TREES = 20000
LGBM_CONFIGS: list[dict[str, Any]] = [
    {
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    {
        "num_leaves": 63,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    {
        "num_leaves": 127,
        "learning_rate": 0.03,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
]


def section(title: str) -> list[str]:
    """Return report lines for a top-level section heading."""
    return ["", "=" * LINE_WIDTH, title, "=" * LINE_WIDTH]


def fmt_cop(value: float) -> str:
    """Format a COP amount with thousands separators."""
    return f"{value:,.0f}"


def fmt_m(value: float) -> str:
    """Format a COP amount in millions."""
    return f"{value / 1_000_000:,.2f}M"


def regression_metrics(y_true_cop: np.ndarray, y_pred_cop: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, R² and bias in COP."""
    y_true = np.asarray(y_true_cop, dtype=np.float64)
    y_pred = np.asarray(y_pred_cop, dtype=np.float64)
    errors = y_pred - y_true
    return {
        "n": int(y_true.size),
        "mae_cop": float(np.mean(np.abs(errors))),
        "rmse_cop": float(np.sqrt(np.mean(errors**2))),
        "mape_pct": float(np.mean(np.abs(errors / y_true)) * 100),
        "r2": float(r2_score(y_true, y_pred)),
        "bias_cop": float(np.mean(errors)),
    }


def load_metadata() -> dict[str, Any]:
    """Load the preprocessing metadata."""
    return json.loads(
        (DATA_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )


def load_nn_model(metadata: dict[str, Any]) -> tuple[FasecoldaMLP, dict[str, Any]]:
    """Rebuild the selected MLP from the saved checkpoint."""
    checkpoint = torch.load(MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = FasecoldaMLP(
        cat_columns=config["cat_columns"],
        num_columns=config["num_columns"],
        cat_cardinalities=config["cat_cardinalities"],
        embedding_dims=config["embedding_dims"],
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
        output_bias=config["output_bias"],
        residual=config.get("residual", False),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


@torch.no_grad()
def predict_nn(
    model: FasecoldaMLP,
    frame: pd.DataFrame,
    cat_columns: list[str],
    num_columns: list[str],
    batch_size: int = 512,
) -> np.ndarray:
    """Predict prices (millones de COP) in batches."""
    cat_tensor = torch.tensor(
        frame[cat_columns].to_numpy(dtype=np.int64), dtype=torch.long
    )
    num_tensor = torch.tensor(
        frame[num_columns].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    predictions: list[np.ndarray] = []
    for start in range(0, len(frame), batch_size):
        cat_batch = cat_tensor[start : start + batch_size]
        num_batch = num_tensor[start : start + batch_size]
        predictions.append(model(cat_batch, num_batch).numpy())
    return np.concatenate(predictions).astype(np.float64)


def build_lightgbm_frames(
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, list[str]]:
    """Build the same-information feature frames used by the LightGBM baseline."""
    feature_columns = metadata["lgbm_feature_columns"]
    cat_columns = [
        column
        for column in feature_columns
        if column.endswith("_code")
    ]
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    test = pd.read_parquet(DATA_DIR / "test.parquet")

    x_train = train[feature_columns].copy()
    x_val = val[feature_columns].copy()
    x_test = test[feature_columns].copy()
    for column in cat_columns:
        for frame in (x_train, x_val, x_test):
            frame[column] = frame[column].astype("int32")

    y_train = train["precio_millones"].astype("float64")
    y_val = val["precio_millones"].astype("float64")
    y_test = test["precio_millones"].astype("float64")
    return x_train, x_val, x_test, y_train, y_val, y_test, cat_columns


def floored_cop(pred_millones: np.ndarray) -> np.ndarray:
    """Convert millones de COP to COP and apply the positivity floor."""
    return np.clip(np.asarray(pred_millones, dtype=np.float64) * 1_000_000, MIN_PRICE_COP, None)


def predict_lightgbm(model: lgb.LGBMRegressor, frame: pd.DataFrame) -> np.ndarray:
    """Predict prices (millones de COP) with a LightGBM model trained on log1p."""
    return inverse_target_transform(model.predict(frame), LGBM_TARGET_TRANSFORM)


def select_ensemble_weights(
    y_val_cop: np.ndarray, val_predictions: dict[str, np.ndarray]
) -> tuple[dict[str, float], float]:
    """Grid-search linear blend weights (sum 1) that minimise validation MAE."""
    best_weights: dict[str, float] | None = None
    best_mae = float("inf")
    for nn_weight in ENSEMBLE_WEIGHT_GRID:
        for log_weight in ENSEMBLE_WEIGHT_GRID:
            l1_weight = round(1.0 - nn_weight - log_weight, 2)
            if l1_weight < 0:
                continue
            weights = {
                "nn": float(nn_weight),
                "lightgbm_log": float(log_weight),
                "lightgbm_l1": float(l1_weight),
            }
            mae = regression_metrics(
                y_val_cop, floored_cop(blend_linear(val_predictions, weights))
            )["mae_cop"]
            if mae < best_mae:
                best_weights, best_mae = weights, mae
    if best_weights is None:
        raise RuntimeError("Ensemble weight search failed")
    return best_weights, best_mae


def train_lightgbm_l1(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    cat_columns: list[str],
) -> tuple[lgb.LGBMRegressor, dict[str, Any]]:
    """LightGBM with L1 loss on raw millones; config chosen by validation MAE.

    On its own it is weaker than the log1p model, but its errors differ, which
    helps the ensemble's MAE.
    """
    best_model: lgb.LGBMRegressor | None = None
    best_info: dict[str, Any] | None = None
    y_val_cop = y_val.to_numpy(dtype=np.float64) * 1_000_000
    for index, config in enumerate(LGBM_CONFIGS):
        start_time = time.perf_counter()
        model = lgb.LGBMRegressor(
            objective="l1",
            n_estimators=LGBM_L1_MAX_TREES,
            random_state=RANDOM_STATE,
            n_jobs=8,
            verbosity=-1,
            **config,
        )
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            eval_metric="l1",
            categorical_feature=cat_columns,
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        elapsed = time.perf_counter() - start_time
        val_mae = regression_metrics(y_val_cop, floored_cop(model.predict(x_val)))["mae_cop"]
        print(
            f"LightGBM L1 candidate {index + 1}: best_iter={model.best_iteration_} | "
            f"val MAE={val_mae / 1e6:.3f}M | {elapsed:.1f}s"
        )
        if best_info is None or val_mae < best_info["val_mae_cop"]:
            best_model = model
            best_info = {
                "candidate": index + 1,
                "params": config,
                "best_iteration": int(model.best_iteration_ or model.n_estimators),
                "val_mae_cop": val_mae,
                "train_time_seconds": elapsed,
            }
    if best_model is None or best_info is None:
        raise RuntimeError("LightGBM L1 training failed")
    return best_model, best_info


def train_lightgbm(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    cat_columns: list[str],
) -> tuple[lgb.LGBMRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Tune a small LightGBM grid on log1p(precio_millones).

    Early stopping uses validation RMSE in log space; the candidate is selected
    by validation MAPE in COP, the same criterion used for the MLP.
    """
    candidates: list[dict[str, Any]] = []
    best_model: lgb.LGBMRegressor | None = None
    best_info: dict[str, Any] | None = None
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)
    y_val_cop = y_val.to_numpy(dtype=np.float64) * 1_000_000

    for index, config in enumerate(LGBM_CONFIGS):
        start_time = time.perf_counter()
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=5000,
            random_state=RANDOM_STATE,
            n_jobs=8,
            verbosity=-1,
            **config,
        )
        model.fit(
            x_train,
            y_train_log,
            eval_set=[(x_val, y_val_log)],
            eval_metric="rmse",
            categorical_feature=cat_columns,
            callbacks=[
                lgb.early_stopping(100, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        elapsed = time.perf_counter() - start_time
        val_mape = regression_metrics(
            y_val_cop, floored_cop(predict_lightgbm(model, x_val))
        )["mape_pct"]
        info = {
            "candidate": index + 1,
            "params": config,
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "val_rmse_log": float(model.best_score_["valid_0"]["rmse"]),
            "val_mape_pct": val_mape,
            "train_time_seconds": elapsed,
        }
        candidates.append(info)
        print(
            f"LightGBM candidate {index + 1}: {config} | "
            f"best_iter={info['best_iteration']} | val MAPE={val_mape:.2f}% | {elapsed:.1f}s"
        )
        if best_info is None or val_mape < best_info["val_mape_pct"]:
            best_model = model
            best_info = info

    if best_model is None or best_info is None:
        raise RuntimeError("LightGBM training failed")
    return best_model, best_info, candidates


def plot_predictions(
    y_true_cop: np.ndarray,
    y_pred_cop: np.ndarray,
    metrics: dict[str, float],
    path: Path,
) -> None:
    """Save a log-log predicted-vs-actual scatter plot."""
    true_m = y_true_cop / 1_000_000
    pred_m = y_pred_cop / 1_000_000
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(true_m, pred_m, alpha=0.25, s=10, edgecolors="none")
    low = max(min(float(true_m.min()), float(pred_m.min())), 0.01)
    high = max(float(true_m.max()), float(pred_m.max()))
    axis.plot([low, high], [low, high], "r--", label="perfect prediction")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Real (millones COP)")
    axis.set_ylabel("Predicho (millones COP)")
    axis.set_title(
        "Test: predicho vs real\n"
        f"MAE={metrics['mae_cop'] / 1e6:.2f}M | "
        f"RMSE={metrics['rmse_cop'] / 1e6:.2f}M | R²={metrics['r2']:.3f}"
    )
    axis.legend()
    axis.grid(alpha=0.3, which="both")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_residuals(
    y_true_cop: np.ndarray,
    y_pred_cop: np.ndarray,
    path: Path,
) -> None:
    """Save residuals vs prediction and a residual histogram."""
    residual_m = (y_pred_cop - y_true_cop) / 1_000_000
    pred_m = y_pred_cop / 1_000_000
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].scatter(pred_m, residual_m, alpha=0.25, s=10, edgecolors="none")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Predicho (millones COP)")
    axes[0].set_ylabel("Residuo (predicho - real, millones COP)")
    axes[0].set_title("Residuos vs predicción")
    axes[0].grid(alpha=0.3, which="both")

    axes[1].hist(residual_m, bins=60, alpha=0.8)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1)
    low, high = np.percentile(residual_m, [0.5, 99.5])
    axes[1].set_xlim(low, high)
    axes[1].set_xlabel("Residuo (millones COP)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Distribución de residuos (recortada 0.5-99.5%)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_error_table(
    test_frame: pd.DataFrame, y_pred_cop: np.ndarray, n: int = 10
) -> pd.DataFrame:
    """Return the n rows with the largest absolute prediction error."""
    table = test_frame[
        ["Codigo", "Marca", "Clase", "Referencia1", "Referencia2", "año_modelo", "precio"]
    ].copy()
    table["precio_cop"] = table["precio"].astype("float64")
    table["prediccion_cop"] = y_pred_cop.astype("float64")
    table["error_cop"] = table["prediccion_cop"] - table["precio_cop"]
    table["abs_error_cop"] = table["error_cop"].abs()
    table["ape_pct"] = table["abs_error_cop"] / table["precio_cop"] * 100
    table = table.drop(columns=["precio"])
    return table.nlargest(n, "abs_error_cop").reset_index(drop=True)


def json_safe(value: Any) -> Any:
    """Convert NumPy/pandas values to JSON-serialisable Python values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def main() -> None:
    """Evaluate the NN on test, train LightGBM, and write metrics/report/plots."""
    for directory in (MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata()
    test = pd.read_parquet(DATA_DIR / "test.parquet")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")

    nn_model, nn_config = load_nn_model(metadata)
    nn_raw_outputs = predict_nn(
        nn_model,
        test,
        cat_columns=nn_config["cat_columns"],
        num_columns=nn_config["num_columns"],
    )
    nn_pred_m = inverse_target_transform(
        nn_raw_outputs, nn_config.get("target_transform", "identity")
    )
    nn_raw_cop = nn_pred_m * 1_000_000
    nn_pred_cop = np.clip(nn_raw_cop, MIN_PRICE_COP, None)
    y_test_cop = test["precio"].to_numpy(dtype=np.float64)
    nn_raw_metrics = regression_metrics(y_test_cop, nn_raw_cop)
    nn_metrics = regression_metrics(y_test_cop, nn_pred_cop)
    nn_negative = int((nn_raw_cop < 0).sum())
    nn_below_floor = int((nn_raw_cop < MIN_PRICE_COP).sum())

    (
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test_m,
        cat_columns,
    ) = build_lightgbm_frames(metadata)
    lgbm_model, lgbm_best, lgbm_candidates = train_lightgbm(
        x_train, y_train, x_val, y_val, cat_columns
    )
    lgbm_pred_m = predict_lightgbm(lgbm_model, x_test)
    lgbm_raw_cop = lgbm_pred_m * 1_000_000
    lgbm_pred_cop = np.clip(lgbm_raw_cop, MIN_PRICE_COP, None)
    lgbm_metrics = regression_metrics(y_test_cop, lgbm_pred_cop)
    lgbm_raw_metrics = regression_metrics(y_test_cop, lgbm_raw_cop)
    lgbm_below_floor = int((lgbm_raw_cop < MIN_PRICE_COP).sum())
    lgbm_model.booster_.save_model(str(LGBM_MODEL_PATH))

    l1_model, l1_best = train_lightgbm_l1(x_train, y_train, x_val, y_val, cat_columns)
    l1_pred_m = l1_model.predict(x_test).astype(np.float64)
    l1_metrics = regression_metrics(y_test_cop, floored_cop(l1_pred_m))
    l1_model.booster_.save_model(str(LGBM_L1_MODEL_PATH))

    # Ensemble: linear blend weights chosen on validation MAE, test scored once.
    nn_val_m = inverse_target_transform(
        predict_nn(
            nn_model,
            val,
            cat_columns=nn_config["cat_columns"],
            num_columns=nn_config["num_columns"],
        ),
        nn_config.get("target_transform", "identity"),
    )
    y_val_cop = val["precio"].to_numpy(dtype=np.float64)
    ensemble_weights, ensemble_val_mae = select_ensemble_weights(
        y_val_cop,
        {
            "nn": nn_val_m,
            "lightgbm_log": predict_lightgbm(lgbm_model, x_val),
            "lightgbm_l1": l1_model.predict(x_val).astype(np.float64),
        },
    )
    ensemble_pred_cop = floored_cop(
        blend_linear(
            {"nn": nn_pred_m, "lightgbm_log": lgbm_pred_m, "lightgbm_l1": l1_pred_m},
            ensemble_weights,
        )
    )
    ensemble_metrics = regression_metrics(y_test_cop, ensemble_pred_cop)
    weights_text = " | ".join(f"{name}={weight:.2f}" for name, weight in ensemble_weights.items())
    # Serving config: predict.py and the web app blend with these exact weights.
    ENSEMBLE_CONFIG_PATH.write_text(
        json.dumps(
            {
                "blend": "linear",
                "selection_metric": "val_mae",
                "weights": ensemble_weights,
                "lightgbm_log_model": str(LGBM_MODEL_PATH.relative_to(PROJECT_ROOT)),
                "lightgbm_l1_model": str(LGBM_L1_MODEL_PATH.relative_to(PROJECT_ROOT)),
                "lightgbm_feature_columns": metadata["lgbm_feature_columns"],
                "val_mae_cop": ensemble_val_mae,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Ensemble: {weights_text} | val MAE={ensemble_val_mae / 1e6:.3f}M | "
        f"test MAE={ensemble_metrics['mae_cop'] / 1e6:.3f}M | "
        f"test MAPE={ensemble_metrics['mape_pct']:.2f}%"
    )

    comparison = {
        "winner_by_rmse": "LightGBM" if lgbm_metrics["rmse_cop"] < nn_metrics["rmse_cop"] else "NN",
        "winner_by_mape": "LightGBM" if lgbm_metrics["mape_pct"] < nn_metrics["mape_pct"] else "NN",
        "delta_mae_pct": (lgbm_metrics["mae_cop"] / nn_metrics["mae_cop"] - 1) * 100,
        "delta_rmse_pct": (lgbm_metrics["rmse_cop"] / nn_metrics["rmse_cop"] - 1) * 100,
        "delta_mape_pp": lgbm_metrics["mape_pct"] - nn_metrics["mape_pct"],
        "delta_r2": lgbm_metrics["r2"] - nn_metrics["r2"],
    }

    plot_predictions(y_test_cop, nn_pred_cop, nn_metrics, PRED_PLOT_PATH)
    plot_residuals(y_test_cop, nn_pred_cop, RESID_PLOT_PATH)

    nn_errors = build_error_table(test, nn_pred_cop, n=10)
    lgbm_errors = build_error_table(test, lgbm_pred_cop, n=10)
    nn_errors.to_csv(TOP10_PATH, index=False)

    importance = pd.Series(
        lgbm_model.booster_.feature_importance(importance_type="gain"),
        index=metadata["lgbm_feature_columns"],
    ).sort_values(ascending=False)

    test_median = float(np.median(y_test_cop))
    test_mean = float(np.mean(y_test_cop))
    test_max = float(np.max(y_test_cop))
    baseline_path = OUTPUTS_DIR / "metrics_linear_baseline.json"
    baseline_nn: dict[str, Any] | None = None
    baseline_deltas: dict[str, float] | None = None
    if baseline_path.exists():
        baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_nn = baseline_payload.get("nn")
        if baseline_nn is not None:
            baseline_deltas = {
                "mae_pct": (nn_metrics["mae_cop"] / baseline_nn["mae_cop"] - 1) * 100,
                "rmse_pct": (nn_metrics["rmse_cop"] / baseline_nn["rmse_cop"] - 1) * 100,
                "mape_pp": nn_metrics["mape_pct"] - baseline_nn["mape_pct"],
                "r2": nn_metrics["r2"] - baseline_nn["r2"],
            }
    comparison_table = [
        ("MAE", nn_metrics["mae_cop"], lgbm_metrics["mae_cop"], comparison["delta_mae_pct"]),
        ("RMSE", nn_metrics["rmse_cop"], lgbm_metrics["rmse_cop"], comparison["delta_rmse_pct"]),
        ("MAPE (%)", nn_metrics["mape_pct"], lgbm_metrics["mape_pct"], comparison["delta_mape_pp"]),
        ("R²", nn_metrics["r2"], lgbm_metrics["r2"], comparison["delta_r2"]),
    ]

    report: list[str] = [
        "=" * LINE_WIDTH,
        "FASECOLDA - PHASE 4 EVALUATION REPORT",
        "=" * LINE_WIDTH,
        f"Generated at        : {datetime.now().isoformat(timespec='seconds')}",
        f"Test rows           : {len(test):,}",
        f"Test vehicles       : {test['Codigo'].nunique():,}",
        f"Test price median   : {fmt_cop(test_median)} COP ({fmt_m(test_median)})",
        f"Test price mean     : {fmt_cop(test_mean)} COP ({fmt_m(test_mean)})",
        f"Test price max      : {fmt_cop(test_max)} COP ({fmt_m(test_max)})",
        f"Selected NN         : {nn_config['loss']} | batch={nn_config['batch_size']} | "
        f"target={nn_config.get('target_transform', 'identity')} | "
        f"hidden={nn_config['hidden_dims']} residual={nn_config.get('residual', False)} | "
        f"{len(nn_config['cat_columns'])} cat + {len(nn_config['num_columns'])} numeric features",
        f"LightGBM features   : {len(metadata['lgbm_feature_columns'])} "
        f"({len(cat_columns)} categorical)",
    ]

    report += section("1. NEURAL NETWORK TEST METRICS")
    report.append(
        f"Target transform    : {nn_config.get('target_transform', 'identity')} "
        f"(metrics back-transformed to COP)"
    )
    report.append(f"MAE                 : {fmt_cop(nn_metrics['mae_cop'])} COP ({fmt_m(nn_metrics['mae_cop'])})")
    report.append(f"RMSE                : {fmt_cop(nn_metrics['rmse_cop'])} COP ({fmt_m(nn_metrics['rmse_cop'])})")
    report.append(f"MAPE                : {nn_metrics['mape_pct']:.2f}%")
    report.append(f"R²                  : {nn_metrics['r2']:.4f}")
    report.append(f"Bias (pred - real)  : {fmt_cop(nn_metrics['bias_cop'])} COP")
    report.append(f"Raw NN MAPE         : {nn_raw_metrics['mape_pct']:.2f}% (before the positivity floor)")
    report.append(
        f"Positivity floor    : {fmt_cop(MIN_PRICE_COP)} COP | "
        f"{nn_below_floor} NN predictions clipped ({nn_negative} negative) | "
        f"LightGBM clipped: {lgbm_below_floor}"
    )
    report.append("")
    report.append(
        f"Interpretation: on average the NN is off by {fmt_m(nn_metrics['mae_cop'])} COP "
        f"({nn_metrics['mae_cop'] / test_median * 100:.1f}% of the test median price)."
    )
    report.append(
        f"RMSE is {nn_metrics['rmse_cop'] / nn_metrics['mae_cop']:.2f}x the MAE, "
        "which indicates that a few expensive vehicles dominate the largest errors."
    )

    report += section("2. LIGHTGBM BASELINE TEST METRICS")
    report.append(
        f"Best params         : num_leaves={lgbm_best['params']['num_leaves']} | "
        f"learning_rate={lgbm_best['params']['learning_rate']} | "
        f"min_child_samples={lgbm_best['params']['min_child_samples']}"
    )
    report.append(
        f"Best iteration      : {lgbm_best['best_iteration']} | "
        f"val MAPE={lgbm_best['val_mape_pct']:.2f}% | "
        f"val RMSE(log)={lgbm_best['val_rmse_log']:.4f} | "
        f"time={lgbm_best['train_time_seconds']:.1f}s"
    )
    report.append(f"Target transform    : {LGBM_TARGET_TRANSFORM} (selected by validation MAPE)")
    report.append(f"MAE                 : {fmt_cop(lgbm_metrics['mae_cop'])} COP ({fmt_m(lgbm_metrics['mae_cop'])})")
    report.append(f"RMSE                : {fmt_cop(lgbm_metrics['rmse_cop'])} COP ({fmt_m(lgbm_metrics['rmse_cop'])})")
    report.append(f"MAPE                : {lgbm_metrics['mape_pct']:.2f}%")
    report.append(f"Raw MAPE            : {lgbm_raw_metrics['mape_pct']:.2f}% (before the positivity floor)")
    report.append(f"R²                  : {lgbm_metrics['r2']:.4f}")
    report.append(f"Bias (pred - real)  : {fmt_cop(lgbm_metrics['bias_cop'])} COP")
    report.append("")
    report.append("Grid candidates:")
    for candidate in lgbm_candidates:
        report.append(
            f"  candidate {candidate['candidate']}: num_leaves="
            f"{candidate['params']['num_leaves']} | lr={candidate['params']['learning_rate']} | "
            f"best_iter={candidate['best_iteration']} | val MAPE="
            f"{candidate['val_mape_pct']:.2f}%"
        )

    report += section("3. NN VS LIGHTGBM COMPARISON")
    report.append(f"{'metric':<12}{'NN':>24}{'LightGBM':>24}{'delta (LGBM vs NN)':>24}")
    for name, nn_value, lgbm_value, delta in comparison_table:
        if name in ("MAPE (%)",):
            report.append(
                f"{name:<12}{nn_value:>23.2f}%{lgbm_value:>23.2f}%{delta:>+23.2f} pp"
            )
        elif name == "R²":
            report.append(
                f"{name:<12}{nn_value:>24.4f}{lgbm_value:>24.4f}{delta:>+24.4f}"
            )
        else:
            report.append(
                f"{name:<12}{fmt_cop(nn_value):>24}{fmt_cop(lgbm_value):>24}"
                f"{delta:>+23.2f}%"
            )
    report.append("")
    report.append(
        f"Winner by RMSE      : {comparison['winner_by_rmse']} "
        f"(LightGBM RMSE {fmt_m(lgbm_metrics['rmse_cop'])} vs NN {fmt_m(nn_metrics['rmse_cop'])})"
    )
    report.append(
        f"Winner by MAPE      : {comparison['winner_by_mape']} "
        f"(LightGBM MAPE {lgbm_metrics['mape_pct']:.2f}% vs NN {nn_metrics['mape_pct']:.2f}%)"
    )
    nn_wins = [
        name
        for name, nn_value, lgbm_value, higher_is_better in (
            ("MAE", nn_metrics["mae_cop"], lgbm_metrics["mae_cop"], False),
            ("RMSE", nn_metrics["rmse_cop"], lgbm_metrics["rmse_cop"], False),
            ("MAPE", nn_metrics["mape_pct"], lgbm_metrics["mape_pct"], False),
            ("R²", nn_metrics["r2"], lgbm_metrics["r2"], True),
        )
        if (nn_value > lgbm_value) == higher_is_better
    ]
    report.append(
        f"Conclusion: with the positivity floor the NN wins {len(nn_wins)} of 4 metrics"
        + (f" ({', '.join(nn_wins)})" if nn_wins else "")
        + f". Raw NN MAPE before the floor: {nn_raw_metrics['mape_pct']:.2f}%; "
        f"{nn_below_floor} NN predictions clipped ({nn_negative} negative)."
    )

    report += section("3b. ENSEMBLE: NN + LIGHTGBM LOG1P + LIGHTGBM L1 (LINEAR BLEND)")
    report.append(
        f"Weights             : {weights_text} "
        f"(chosen on validation MAE {fmt_cop(ensemble_val_mae)} COP)"
    )
    report.append(
        f"LightGBM L1         : num_leaves={l1_best['params']['num_leaves']} | "
        f"best_iter={l1_best['best_iteration']} | "
        f"val MAE={fmt_cop(l1_best['val_mae_cop'])} COP | "
        f"time={l1_best['train_time_seconds']:.1f}s"
    )
    report.append(f"{'model':<14}{'MAE':>18}{'RMSE':>18}{'MAPE':>10}{'R²':>10}")
    for name, values in (
        ("NN", nn_metrics),
        ("LightGBM log", lgbm_metrics),
        ("LightGBM L1", l1_metrics),
        ("Ensemble", ensemble_metrics),
    ):
        report.append(
            f"{name:<14}{fmt_cop(values['mae_cop']):>18}{fmt_cop(values['rmse_cop']):>18}"
            f"{values['mape_pct']:>9.2f}%{values['r2']:>10.4f}"
        )
    report.append("")
    report.append(
        "The CLI and web app serve this ensemble using models/ensemble_config.json."
    )

    report += section("4. CHANGE VS LINEAR-TARGET BASELINE")
    if baseline_nn is None or baseline_deltas is None:
        report.append(
            "Baseline file not found: outputs/metrics_linear_baseline.json "
            "(run the previous linear-target evaluation to compare)."
        )
    else:
        report.append(
            f"{'metric':<10}{'linear target':>22}{'log1p target':>22}{'delta':>18}"
        )
        report.append(
            f"{'MAE':<10}{fmt_cop(baseline_nn['mae_cop']):>22}"
            f"{fmt_cop(nn_metrics['mae_cop']):>22}{baseline_deltas['mae_pct']:>+17.1f}%"
        )
        report.append(
            f"{'RMSE':<10}{fmt_cop(baseline_nn['rmse_cop']):>22}"
            f"{fmt_cop(nn_metrics['rmse_cop']):>22}{baseline_deltas['rmse_pct']:>+17.1f}%"
        )
        report.append(
            f"{'MAPE':<10}{baseline_nn['mape_pct']:>21.2f}%"
            f"{nn_metrics['mape_pct']:>21.2f}%{baseline_deltas['mape_pp']:>+16.2f} pp"
        )
        report.append(
            f"{'R²':<10}{baseline_nn['r2']:>22.4f}"
            f"{nn_metrics['r2']:>22.4f}{baseline_deltas['r2']:>+18.4f}"
        )
        report.append("")
        report.append(
            "Negative MAE/RMSE/MAPE deltas improve; a positive R² delta improves. "
            "This section compares NN targets only."
        )

    report += section("5. TOP 10 NN PREDICTION ERRORS")
    for index, row in nn_errors.iterrows():
        report.append(
            f"{index + 1:>2}. {row['Codigo']} | {row['Marca']} / {row['Clase']} / "
            f"{row['Referencia1']} {row['Referencia2']} | {int(row['año_modelo'])}"
        )
        report.append(
            f"    real={fmt_cop(row['precio_cop'])} COP ({fmt_m(row['precio_cop'])}) | "
            f"pred={fmt_cop(row['prediccion_cop'])} COP ({fmt_m(row['prediccion_cop'])}) | "
            f"abs error={fmt_cop(row['abs_error_cop'])} COP ({fmt_m(row['abs_error_cop'])}) | "
            f"APE={row['ape_pct']:.1f}%"
        )
    report.append("")
    report.append(
        "These are mostly high-value or rare vehicles; they explain why RMSE is much larger than MAE."
    )

    report += section("6. LIGHTGBM FEATURE IMPORTANCE (TOP 10, GAIN)")
    for feature, value in importance.head(10).items():
        report.append(f"  {feature:<24}{value:>16,.1f}")

    report += section("7. SAVED ARTIFACTS")
    report.append(f"Report              : {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Metrics JSON        : {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Top-10 errors CSV   : {TOP10_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Pred vs actual plot : {PRED_PLOT_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Residuals plot      : {RESID_PLOT_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"LightGBM model      : {LGBM_MODEL_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"LightGBM L1 model   : {LGBM_L1_MODEL_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Ensemble config     : {ENSEMBLE_CONFIG_PATH.relative_to(PROJECT_ROOT)}")
    report.append(f"Loss curve (Phase 3): outputs/figures/loss_curve.png")

    report += section("8. NOTES")
    report += [
        "- The test split was used for the first time in this phase; no tuning used it.",
        "- LightGBM uses the same feature information as the NN (raw numerics instead of scaled numerics) and, like the NN, fits log1p(precio_millones).",
        "- The ensemble is a linear blend of the NN, LightGBM log1p and LightGBM L1 (raw millones); its weights are chosen on validation MAE, never on test.",
        "- The NN is trained on log1p(precio_millones), so its loss penalises relative error; metrics are back-transformed with expm1.",
        "- MAPE is sensitive to cheap vehicles; MAE/RMSE in COP are the primary absolute metrics.",
        "- A 30,000 COP floor is applied to both models at inference as a safety net; with the log1p target the NN rarely needs it.",
        "- The raw (unfloored) NN metrics are in metrics.json; the headline table uses the floored predictions.",
        "- The top-10 table is sorted by absolute error in COP, not by percentage error.",
        "- The NN still under-predicts the most expensive vehicles; those cases dominate the RMSE.",
        "- The grouped split prevents exact Codigo and line/version leakage, but Phase 2 reported line-only overlaps (same Marca+Referencia1 with different versions across splits). These metrics measure generalisation to new versions of known lines, not to entirely unseen lines. For a stricter unseen-line evaluation, regroup by Marca+Referencia1 and rerun Phases 2-4.",
        "- Phase 5 deliverables (README, requirements.txt, notebook, and final layout) are present in the repository.",
    ]
    report.append("")
    report.append("=" * LINE_WIDTH)
    report.append("END OF REPORT")
    report.append("=" * LINE_WIDTH)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "test": {
            "rows": int(len(test)),
            "vehicles": int(test["Codigo"].nunique()),
            "median_price_cop": test_median,
            "mean_price_cop": test_mean,
            "max_price_cop": test_max,
        },
        "nn": nn_metrics,
        "nn_raw": nn_raw_metrics,
        "nn_target_transform": nn_config.get("target_transform", "identity"),
        "nn_selection_metric": nn_config.get("selection_metric", "val_rmse"),
        "lightgbm": {
            **lgbm_metrics,
            "best_params": lgbm_best["params"],
            "best_iteration": lgbm_best["best_iteration"],
            "target_transform": LGBM_TARGET_TRANSFORM,
            "val_mape_pct": lgbm_best["val_mape_pct"],
            "val_rmse_log": lgbm_best["val_rmse_log"],
            "train_time_seconds": lgbm_best["train_time_seconds"],
            "candidates": lgbm_candidates,
        },
        "lightgbm_raw": lgbm_raw_metrics,
        "lightgbm_l1": {**l1_metrics, **l1_best},
        "ensemble": {
            **ensemble_metrics,
            "weights": ensemble_weights,
            "val_mae_cop": ensemble_val_mae,
            "selection_metric": "val_mae",
            "blend": "linear",
        },
        "comparison": comparison,
        "positivity_floor_cop": MIN_PRICE_COP,
        "nn_predictions_clipped": nn_below_floor,
        "nn_negative_predictions": nn_negative,
        "lightgbm_predictions_clipped": lgbm_below_floor,
        "top10_nn_errors": nn_errors.to_dict(orient="records"),
        "top10_lightgbm_errors": lgbm_errors.to_dict(orient="records"),
        "lightgbm_feature_importance_top10": {
            key: float(value) for key, value in importance.head(10).items()
        },
        "plots": {
            "pred_vs_actual": str(PRED_PLOT_PATH.relative_to(PROJECT_ROOT)),
            "residuals": str(RESID_PLOT_PATH.relative_to(PROJECT_ROOT)),
            "loss_curve": "outputs/figures/loss_curve.png",
        },
        "models": {
            "nn": "models/best_model.pt",
            "nn_linear_baseline": "models/best_model_linear.pt",
            "lightgbm": str(LGBM_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "lightgbm_l1": str(LGBM_L1_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "ensemble_config": str(ENSEMBLE_CONFIG_PATH.relative_to(PROJECT_ROOT)),
        },
    }
    if baseline_nn is not None and baseline_deltas is not None:
        payload["linear_target_baseline"] = {
            "mae_cop": baseline_nn["mae_cop"],
            "rmse_cop": baseline_nn["rmse_cop"],
            "mape_pct": baseline_nn["mape_pct"],
            "r2": baseline_nn["r2"],
            "source": str(baseline_path.relative_to(PROJECT_ROOT)),
        }
        payload["delta_vs_linear_baseline"] = baseline_deltas
    text = "\n".join(report) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    METRICS_PATH.write_text(
        json.dumps(payload, indent=2, default=json_safe, ensure_ascii=False),
        encoding="utf-8",
    )
    print(text)


if __name__ == "__main__":
    main()
