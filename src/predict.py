#!/usr/bin/env python3
"""Predict Fasecolda vehicle prices with the MLP + LightGBM ensemble (3 models).

Usage:
    python src/predict.py --input data/examples/example_input.csv \
        --output outputs/predictions.csv [--model ensemble|nn]

By default predictions are a linear blend of the MLP, LightGBM log1p and
LightGBM L1, with the weights saved by src/evaluate.py in
models/ensemble_config.json. If that file or a LightGBM model is missing, the
MLP alone is used.

The input CSV must contain at least ``Marca``, ``Referencia1`` and
``año_modelo``. Other raw columns are optional and receive sensible defaults.
If a ``precio`` column is present it is used only to report the error.
The model is trained on log1p(precio_millones); predictions are back-transformed
with expm1 and floored at the minimum observed price (30,000 COP) as a safety
net against extreme extrapolation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    CATEGORICAL_FEATURES,
    MIN_PRICE_COP,
    NUMERIC_FEATURES,
    add_engineered_features,
    blend_linear,
    clean_categoricals,
    encode_categories,
    inverse_target_transform,
)
from src.model import FasecoldaMLP  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "examples" / "example_input.csv"
DEFAULT_OUTPUT = OUTPUTS_DIR / "predictions.csv"
ENSEMBLE_CONFIG_PATH = MODELS_DIR / "ensemble_config.json"

REQUIRED_COLUMNS = ["Marca", "Referencia1", "año_modelo"]
OPTIONAL_DEFAULTS: dict[str, Any] = {
    "Referencia2": "UNKNOWN",
    "Clase": "UNKNOWN",
    "Combustible": "UNKNOWN",
    "Transmision": "UNKNOWN",
    "TipoCaja": "UNKNOWN",
    "Nacionalidad": "UNKNOWN",
    "Servicio": "Particular",
    "Novedad": "M",
    "Cilindraje": 0,
    "Potencia": 0,
    "Peso": 0,
    "CapacidadPasajeros": 0,
    "CapacidadCarga": 0,
    "Ejes": 0,
    "Puertas": 0,
    "AireAcondicionado": 0,
    "Importado": 0,
    "PesoCategoria": 0,
}
NUMERIC_INPUT_COLUMNS = [
    "Cilindraje",
    "Potencia",
    "Peso",
    "CapacidadPasajeros",
    "CapacidadCarga",
    "Ejes",
    "Puertas",
    "AireAcondicionado",
    "Importado",
    "PesoCategoria",
    "año_modelo",
]


def load_model() -> tuple[FasecoldaMLP, dict[str, Any], dict[str, Any]]:
    """Load the checkpoint, rebuild the network and return its config."""
    metadata = json.loads(
        (PROJECT_ROOT / "data" / "processed" / "preprocessing_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    checkpoint = torch.load(
        MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=False
    )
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
    return model, config, metadata


EnsembleBundle = tuple[dict[str, lgb.Booster], dict[str, Any]]
LGBM_MODEL_KEYS = {"lightgbm_log": "lightgbm_log_model", "lightgbm_l1": "lightgbm_l1_model"}


def load_ensemble() -> EnsembleBundle | None:
    """Load the LightGBM boosters and blend weights, or None if not available."""
    if not ENSEMBLE_CONFIG_PATH.exists():
        return None
    ensemble_config = json.loads(ENSEMBLE_CONFIG_PATH.read_text(encoding="utf-8"))
    if "weights" not in ensemble_config:
        return None  # older config format; rerun src/evaluate.py
    boosters: dict[str, lgb.Booster] = {}
    for name, key in LGBM_MODEL_KEYS.items():
        model_path = PROJECT_ROOT / ensemble_config[key]
        if not model_path.exists():
            return None
        boosters[name] = lgb.Booster(model_file=str(model_path))
    return boosters, ensemble_config


def predict_prices(
    model: FasecoldaMLP,
    frame: pd.DataFrame,
    config: dict[str, Any],
    ensemble: EnsembleBundle | None,
    batch_size: int = 512,
) -> np.ndarray:
    """Predict prices in millones de COP with the ensemble, or the MLP if None.

    The ensemble is a linear blend of the MLP, LightGBM on log1p (back-transformed
    with expm1) and LightGBM L1 on raw millones, with weights from
    models/ensemble_config.json.
    """
    nn_pred_m = predict(model, frame, config, batch_size=batch_size)
    if ensemble is None:
        return nn_pred_m
    boosters, ensemble_config = ensemble
    features = frame[ensemble_config["lightgbm_feature_columns"]].copy()
    for column in features.columns:
        if column.endswith("_code"):
            features[column] = features[column].astype("int32")
    predictions = {
        "nn": nn_pred_m,
        "lightgbm_log": inverse_target_transform(
            boosters["lightgbm_log"].predict(features), "log1p"
        ),
        "lightgbm_l1": boosters["lightgbm_l1"].predict(features).astype(np.float64),
    }
    return blend_linear(predictions, ensemble_config["weights"])


def describe_predictor(config: dict[str, Any], ensemble: EnsembleBundle | None) -> str:
    """One-line description of the model that produces the predictions."""
    hidden = config["hidden_dims"]
    layers = (
        f"{len(hidden)}x{hidden[0]}"
        if len(set(hidden)) == 1
        else "-".join(str(width) for width in hidden)
    )
    nn_text = f"MLP {layers}{' residual' if config.get('residual', False) else ''}"
    if ensemble is None:
        return nn_text
    weights = ensemble[1]["weights"]
    return (
        f"Ensemble: {nn_text} ({weights['nn']:.2f}) + LightGBM log1p "
        f"({weights['lightgbm_log']:.2f}) + LightGBM L1 ({weights['lightgbm_l1']:.2f})"
    )


def normalize_categoricals(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise the categorical values to the conventions used in training."""
    normalised = frame.copy()
    for column in ("Marca", "Referencia1", "Referencia2", "Clase", "TipoCaja"):
        normalised[column] = normalised[column].astype("string").str.strip().str.upper()
    normalised["Servicio"] = normalised["Servicio"].astype("string").str.strip().str.title()
    return clean_categoricals(normalised)


def prepare_input(
    input_frame: pd.DataFrame, metadata: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the same feature engineering, mappings and scaler used in training."""
    frame = input_frame.copy()
    missing_required = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_required:
        raise ValueError(
            f"Missing required columns: {missing_required}. "
            f"Required: {REQUIRED_COLUMNS}"
        )

    missing_optional = [column for column in OPTIONAL_DEFAULTS if column not in frame.columns]
    for column, default in OPTIONAL_DEFAULTS.items():
        if column not in frame.columns:
            frame[column] = default

    for column in NUMERIC_INPUT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame["año_modelo"].isna().any():
        raise ValueError("Column año_modelo contains null or non-numeric values")
    frame["año_modelo"] = frame["año_modelo"].astype(int)
    out_of_range_years = sorted(
        {
            int(year)
            for year in frame.loc[
                (frame["año_modelo"] < 1970) | (frame["año_modelo"] > 2017),
                "año_modelo",
            ]
        }
    )
    for column in NUMERIC_INPUT_COLUMNS:
        if column != "año_modelo":
            frame[column] = frame[column].fillna(0)

    frame = normalize_categoricals(frame)
    frame = add_engineered_features(frame)

    mappings = {
        column: metadata["categorical_features"][column]["mapping"]
        for column in CATEGORICAL_FEATURES
    }
    unseen: dict[str, dict[str, int]] = {}
    for column, mapping in mappings.items():
        values = frame[column].astype("string").fillna("UNKNOWN")
        not_seen = ~values.isin(set(mapping.keys()))
        if bool(not_seen.any()):
            unseen[column] = {
                str(value): int(count)
                for value, count in values[not_seen].value_counts().items()
            }

    frame = encode_categories(frame, mappings)
    for column in NUMERIC_FEATURES:
        mean = float(metadata["scaler"]["mean"][column])
        scale = float(metadata["scaler"]["scale"][column])
        frame[f"{column}_scaled"] = (
            (frame[column].astype("float64") - mean) / scale
        ).astype("float32")

    return frame, {
        "missing_optional": missing_optional,
        "unseen_categories": unseen,
        "out_of_range_years": out_of_range_years,
    }


@torch.no_grad()
def predict(
    model: FasecoldaMLP,
    frame: pd.DataFrame,
    config: dict[str, Any],
    batch_size: int = 512,
) -> np.ndarray:
    """Predict prices in millones de COP (back-transformed from log1p)."""
    cat_tensor = torch.tensor(
        frame[config["cat_columns"]].to_numpy(dtype=np.int64), dtype=torch.long
    )
    num_tensor = torch.tensor(
        frame[config["num_columns"]].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    predictions: list[np.ndarray] = []
    for start in range(0, len(frame), batch_size):
        cat_batch = cat_tensor[start : start + batch_size]
        num_batch = num_tensor[start : start + batch_size]
        predictions.append(model(cat_batch, num_batch).numpy())
    raw_outputs = np.concatenate(predictions).astype(np.float64)
    return inverse_target_transform(
        raw_outputs, config.get("target_transform", "identity")
    )


def fmt_cop(value: float) -> str:
    """Format a COP amount."""
    return f"{value:,.0f}"


def main() -> None:
    """Load the model, read a CSV and write predictions in COP."""
    parser = argparse.ArgumentParser(description="Predict Fasecolda vehicle prices.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--model",
        choices=["ensemble", "nn"],
        default="ensemble",
        help="ensemble (default; falls back to nn if its files are missing) or nn",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model, config, metadata = load_model()
    ensemble = load_ensemble() if args.model == "ensemble" else None
    if args.model == "ensemble" and ensemble is None:
        print("Ensemble files not found; run src/evaluate.py. Using the MLP alone.")
    input_frame = pd.read_csv(args.input)
    prepared, report = prepare_input(input_frame, metadata)

    predictions_m = predict_prices(
        model, prepared, config, ensemble, batch_size=args.batch_size
    )
    raw_cop = predictions_m * 1_000_000
    clipped_cop = np.clip(raw_cop, MIN_PRICE_COP, None)
    result = input_frame.copy()
    result["prediccion_raw_cop"] = raw_cop
    result["prediccion_cop"] = clipped_cop
    result["prediccion_millones"] = clipped_cop / 1_000_000

    if "precio" in result.columns:
        reference = pd.to_numeric(result["precio"], errors="coerce")
        result["error_cop"] = result["prediccion_cop"] - reference
        result["ape_pct"] = result["error_cop"].abs() / reference * 100

    result.to_csv(args.output, index=False)

    print(
        f"Model: {describe_predictor(config, ensemble)} | "
        f"target={config.get('target_transform', 'identity')}"
    )
    print(f"Input rows: {len(input_frame)}")
    clipped = int((raw_cop < MIN_PRICE_COP).sum())
    print(f"Positivity floor: {fmt_cop(MIN_PRICE_COP)} COP | {clipped} rows clipped")
    print(
        f"Prediction summary (COP): mean={fmt_cop(result['prediccion_cop'].mean())} | "
        f"median={fmt_cop(result['prediccion_cop'].median())} | "
        f"min={fmt_cop(result['prediccion_cop'].min())} | "
        f"max={fmt_cop(result['prediccion_cop'].max())}"
    )
    if report["missing_optional"]:
        print(f"Defaults applied to missing columns: {report['missing_optional']}")
    if report["out_of_range_years"]:
        print(
            "Warning: año_modelo outside the training range 1970-2017: "
            f"{report['out_of_range_years']} (extrapolation)"
        )
    if report["unseen_categories"]:
        print("Unseen categories mapped to OTROS:")
        for column, values in report["unseen_categories"].items():
            print(f"  {column}: {values}")
    if "precio" in result.columns:
        valid = result["ape_pct"].notna()
        if valid.any():
            print(
                f"Input-row MAE: {fmt_cop(result.loc[valid, 'error_cop'].abs().mean())} COP | "
                f"MAPE: {result.loc[valid, 'ape_pct'].mean():.2f}%"
            )

    preview_columns = [
        column
        for column in (
            "Marca",
            "Referencia1",
            "Referencia2",
            "año_modelo",
            "prediccion_cop",
            "precio",
            "error_cop",
            "ape_pct",
        )
        if column in result.columns
    ]
    print("\nPreview:")
    print(result[preview_columns].head(10).to_string(index=False))
    print(f"\nSaved predictions to: {args.output}")


if __name__ == "__main__":
    main()
