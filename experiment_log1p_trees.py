#!/usr/bin/env python3
"""Experiment: tree models on a log1p target vs the existing MLP.

Reads the project's processed splits and saved MLP checkpoint; writes nothing
into the project. Model selection uses validation MAPE only; test is scored once.

Usage:
    python experiment_log1p_trees.py <project_root>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import MIN_PRICE_COP, RANDOM_STATE, inverse_target_transform  # noqa: E402
from src.evaluate import (  # noqa: E402
    LGBM_CONFIGS,
    build_lightgbm_frames,
    load_metadata,
    load_nn_model,
    predict_nn,
    regression_metrics,
)

DATA_DIR = PROJECT_ROOT / "data" / "processed"


def to_cop(pred_millones: np.ndarray) -> np.ndarray:
    """Millones -> COP with the same positivity floor as evaluate.py."""
    return np.maximum(np.asarray(pred_millones) * 1e6, MIN_PRICE_COP)


def mape(y_true_m: np.ndarray, pred_m: np.ndarray) -> float:
    return regression_metrics(np.asarray(y_true_m) * 1e6, to_cop(pred_m))["mape_pct"]


def main() -> None:
    metadata = load_metadata()
    x_tr, x_va, x_te, y_tr, y_va, y_te = build_lightgbm_frames(metadata)[:6]
    cat_cols = build_lightgbm_frames(metadata)[6]
    ly_tr, ly_va = np.log1p(y_tr), np.log1p(y_va)
    print(f"rows train/val/test: {len(x_tr)}/{len(x_va)}/{len(x_te)}")

    results: dict[str, dict] = {}
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}

    # --- MLP (existing checkpoint) -------------------------------------------
    model, config = load_nn_model(metadata)
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    for name, frame, store in (("val", val_df, val_preds), ("test", test_df, test_preds)):
        raw = predict_nn(model, frame, config["cat_columns"], config["num_columns"])
        store["mlp"] = inverse_target_transform(raw, "log1p")
    print(f"MLP          val MAPE {mape(y_va, val_preds['mlp']):6.2f}%")

    # --- LightGBM on log1p, selected by val MAPE ------------------------------
    best = None
    for i, cfg in enumerate(LGBM_CONFIGS, 1):
        t0 = time.perf_counter()
        m = lgb.LGBMRegressor(objective="regression", n_estimators=5000,
                              random_state=RANDOM_STATE, n_jobs=8, verbosity=-1, **cfg)
        m.fit(x_tr, ly_tr, eval_set=[(x_va, ly_va)], categorical_feature=cat_cols,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        p = np.expm1(m.predict(x_va))
        score = mape(y_va, p)
        print(f"LGBM log1p #{i} val MAPE {score:6.2f}% iter={m.best_iteration_} "
              f"({time.perf_counter() - t0:.1f}s)")
        if best is None or score < best[0]:
            best = (score, m)
    val_preds["lgbm_log1p"] = np.expm1(best[1].predict(x_va))
    test_preds["lgbm_log1p"] = np.expm1(best[1].predict(x_te))

    # --- Random Forest on log1p, selected by val MAPE -------------------------
    best = None
    for leaf in (1, 3, 5):
        t0 = time.perf_counter()
        m = RandomForestRegressor(n_estimators=400, min_samples_leaf=leaf, max_features=0.5,
                                  n_jobs=-1, random_state=RANDOM_STATE)
        m.fit(x_tr, ly_tr)
        p = np.expm1(m.predict(x_va))
        score = mape(y_va, p)
        print(f"RF log1p leaf={leaf} val MAPE {score:6.2f}% ({time.perf_counter() - t0:.1f}s)")
        if best is None or score < best[0]:
            best = (score, m)
    val_preds["rf_log1p"] = np.expm1(best[1].predict(x_va))
    test_preds["rf_log1p"] = np.expm1(best[1].predict(x_te))

    # --- Ensemble MLP + LGBM in log space, weight chosen on val ---------------
    def blend(store: dict, w: float) -> np.ndarray:
        return np.expm1(w * np.log1p(np.maximum(store["mlp"], 0))
                        + (1 - w) * np.log1p(np.maximum(store["lgbm_log1p"], 0)))

    weights = np.round(np.arange(0, 1.01, 0.05), 2)
    w_best = min(weights, key=lambda w: mape(y_va, blend(val_preds, w)))
    val_preds["ensemble"] = blend(val_preds, w_best)
    test_preds["ensemble"] = blend(test_preds, w_best)
    print(f"Ensemble weight MLP={w_best:.2f}, LGBM={1 - w_best:.2f}")

    # --- Single test scoring ---------------------------------------------------
    print("\nTEST (COP, floor applied)")
    print(f"{'model':<12}{'val MAPE':>10}{'MAPE':>9}{'MAE (M)':>10}{'RMSE (M)':>10}{'R2':>8}")
    for name in ("mlp", "lgbm_log1p", "rf_log1p", "ensemble"):
        r = regression_metrics(y_te.to_numpy() * 1e6, to_cop(test_preds[name]))
        print(f"{name:<12}{mape(y_va, val_preds[name]):>9.2f}%{r['mape_pct']:>8.2f}%"
              f"{r['mae_cop'] / 1e6:>10.2f}{r['rmse_cop'] / 1e6:>10.2f}{r['r2']:>8.4f}")


if __name__ == "__main__":
    main()
