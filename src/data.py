"""Data loading and preprocessing for the Fasecolda vehicle-price project.

The raw export has one row per vehicle/configuration and one column per model
year (1970-2018). Phase 1 showed that the 2018 column is a current commercial
value shared by every row, so Phase 2 excludes it and uses 1970-2017 as the
model-year price panel.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RAW_CSV: Path = PROJECT_ROOT / "data" / "raw" / "Guia_CSV_251_2.csv"
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE: int = 42
REFERENCE_YEAR: int = 2019
FIRST_MODEL_YEAR: int = 1970
LAST_MODEL_YEAR: int = 2018
MIN_PRICE_COP: float = 30_000.0  # minimum positive price observed in the panel

# Training target transform. The MLP fits log1p(precio_millones) so that the
# loss penalises relative error, which aligns the optimisation with MAPE.
# Predictions are mapped back to millones de COP with expm1.
TARGET_TRANSFORM: str = "log1p"


def inverse_target_transform(
    values: np.ndarray, transform: str = TARGET_TRANSFORM
) -> np.ndarray:
    """Map model outputs back to millones de COP.

    Args:
        values: Predictions in the training-target space.
        transform: Transform used during training (``log1p`` or ``identity``).

    Returns:
        Prices in millones de COP.
    """
    values = np.asarray(values, dtype=np.float64)
    if transform == "log1p":
        return np.expm1(values)
    if transform == "identity":
        return values
    raise ValueError(f"Unsupported target transform: {transform}")


def blend_linear(predictions: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted sum of predictions in millones de COP (weights sum to 1).

    Args:
        predictions: Model name -> predictions in millones de COP.
        weights: Model name -> weight; every weighted model must be in ``predictions``.
    """
    return sum(
        float(weight) * np.asarray(predictions[name], dtype=np.float64)
        for name, weight in weights.items()
    )


TRAIN_YEARS: list[str] = [
    str(year) for year in range(FIRST_MODEL_YEAR, LAST_MODEL_YEAR)
]
YEAR_COLUMNS: list[str] = [
    str(year) for year in range(FIRST_MODEL_YEAR, LAST_MODEL_YEAR + 1)
]

GROUP_COLUMNS: tuple[str, ...] = ("Marca", "Referencia1", "Referencia2")

# Raw numeric specifications that are standardised before entering the MLP.
NUMERIC_FEATURES: list[str] = [
    "cilindraje",
    "potencia",
    "peso",
    "edad",
    "año_modelo",
    "capacidad_pasajeros",
    "capacidad_carga",
    "ejes",
    "puertas",
]

# High/medium-cardinality categoricals represented with embeddings in the MLP.
CATEGORICAL_FEATURES: list[str] = [
    "marca",
    "linea",
    "version",
    "clase",
    "combustible",
    "tipo_caja",
    "nacionalidad",
    "servicio",
    "traccion",
    "novedad",
]

# Ordinal / binary features that stay as small numeric vectors.
ORDINAL_FEATURES: list[str] = ["novedad_ord", "peso_categoria"]
BINARY_FEATURES: list[str] = ["es_4x4", "aire_acondicionado_bin", "importado_bin"]
ZERO_INDICATORS: list[str] = [
    "peso_is_zero",
    "potencia_is_zero",
    "cilindraje_is_zero",
    "ejes_is_zero",
    "puertas_is_zero",
]

# Raw columns not needed after preprocessing (constant, duplicate or leakage).
UNUSED_COLUMNS: list[str] = [
    "HomologoCodigo",
    "Estado",
    "IdServicio",
    "Um",
    "Bcpp",
    "precio_miles",
]

CATEGORICAL_CODE_COLUMNS: list[str] = [f"{column}_code" for column in CATEGORICAL_FEATURES]
NUMERIC_SCALED_COLUMNS: list[str] = [f"{column}_scaled" for column in NUMERIC_FEATURES]

NN_FEATURE_COLUMNS: list[str] = (
    CATEGORICAL_CODE_COLUMNS
    + NUMERIC_SCALED_COLUMNS
    + ORDINAL_FEATURES
    + BINARY_FEATURES
    + ZERO_INDICATORS
)
LGBM_FEATURE_COLUMNS: list[str] = (
    CATEGORICAL_CODE_COLUMNS
    + NUMERIC_FEATURES
    + ORDINAL_FEATURES
    + BINARY_FEATURES
    + ZERO_INDICATORS
)

# Columns that must never enter the model input.
FORBIDDEN_FEATURE_COLUMNS: set[str] = {
    "Codigo",
    "HomologoCodigo",
    "Bcpp",
    "Importado",
    "2018",
    *YEAR_COLUMNS,
    "precio",
    "precio_millones",
    "precio_miles",
    "grupo",
    "split",
}

STRING_COLUMNS: tuple[str, ...] = ("Codigo", "HomologoCodigo")


def load_raw_data(path: str | Path = RAW_CSV) -> pd.DataFrame:
    """Load the raw Fasecolda CSV preserving zero-padded identifiers."""
    return pd.read_csv(
        path,
        dtype={column: "string" for column in STRING_COLUMNS},
        low_memory=False,
    )


def clean_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalise drivetrain/fuel/country code variants."""
    cleaned = df.copy()
    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].str.strip()

    if "Transmision" in cleaned.columns:
        cleaned["Transmision"] = (
            cleaned["Transmision"].str.upper().str.replace(" ", "", regex=False)
        )
    for column in ("Combustible", "Nacionalidad", "Novedad"):
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].str.upper()
    return cleaned


def make_long_dataset(
    df: pd.DataFrame,
    years: list[str] | None = None,
    price_unit: int = 1_000,
) -> pd.DataFrame:
    """Melt the model-year price columns into (vehicle, model_year, price) rows.

    Args:
        df: Cleaned raw dataframe.
        years: Year columns to melt; defaults to 1970-2017.
        price_unit: Multiplier that converts stored values to COP (thousands).

    Returns:
        Long dataframe with positive prices only, including ``precio`` in COP
        and ``precio_millones`` for numerically stable training.
    """
    selected_years = years if years is not None else TRAIN_YEARS
    id_columns = [column for column in df.columns if column not in YEAR_COLUMNS]
    long_df = df.melt(
        id_vars=id_columns,
        value_vars=selected_years,
        var_name="año_modelo",
        value_name="precio_miles",
    )
    long_df["año_modelo"] = long_df["año_modelo"].astype(int)
    long_df["precio"] = (
        pd.to_numeric(long_df["precio_miles"], errors="coerce").astype("float64")
        * price_unit
    )
    long_df = long_df[
        long_df["precio_miles"].notna() & (long_df["precio_miles"] > 0)
    ].copy()
    long_df["precio"] = long_df["precio"].astype("float64")
    long_df["precio_millones"] = long_df["precio"] / 1_000_000
    return long_df.reset_index(drop=True)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the engineered numeric, binary and categorical columns."""
    featured = df.copy()
    featured["edad"] = REFERENCE_YEAR - featured["año_modelo"]
    featured["novedad_ord"] = (
        featured["Novedad"].map({"N": 2, "M": 1, "A": 0}).astype("int8")
    )

    traccion = featured["Transmision"].fillna("UNKNOWN").str.upper()
    featured["traccion"] = traccion
    featured["es_4x4"] = (traccion == "4X4").astype("int8")
    featured["aire_acondicionado_bin"] = (
        pd.to_numeric(featured["AireAcondicionado"], errors="coerce").fillna(0).astype("int8")
    )
    featured["importado_bin"] = (
        pd.to_numeric(featured["Importado"], errors="coerce").fillna(0).astype("int8")
    )
    featured["peso_categoria"] = (
        pd.to_numeric(featured["PesoCategoria"], errors="coerce").fillna(0).astype("int8")
    )

    # Lower-case aliases keep the feature contract independent of raw headers.
    numeric_aliases = {
        "cilindraje": "Cilindraje",
        "potencia": "Potencia",
        "peso": "Peso",
        "capacidad_pasajeros": "CapacidadPasajeros",
        "capacidad_carga": "CapacidadCarga",
        "ejes": "Ejes",
        "puertas": "Puertas",
    }
    for alias, original in numeric_aliases.items():
        featured[alias] = pd.to_numeric(featured[original], errors="coerce").fillna(0)

    featured["marca"] = featured["Marca"]
    featured["linea"] = featured["Referencia1"]
    featured["version"] = featured["Referencia2"]
    featured["clase"] = featured["Clase"]
    featured["combustible"] = featured["Combustible"].fillna("UNKNOWN")
    featured["tipo_caja"] = featured["TipoCaja"].fillna("UNKNOWN")
    featured["nacionalidad"] = featured["Nacionalidad"].fillna("UNKNOWN")
    featured["servicio"] = featured["Servicio"].fillna("UNKNOWN")
    featured["novedad"] = featured["Novedad"].fillna("UNKNOWN")

    for original, indicator in (
        ("Peso", "peso_is_zero"),
        ("Potencia", "potencia_is_zero"),
        ("Cilindraje", "cilindraje_is_zero"),
        ("Ejes", "ejes_is_zero"),
        ("Puertas", "puertas_is_zero"),
    ):
        values = pd.to_numeric(featured[original], errors="coerce").fillna(0)
        featured[indicator] = (values == 0).astype("int8")

    return featured


def make_group_key(df: pd.DataFrame, group_columns: tuple[str, ...] = GROUP_COLUMNS) -> pd.Series:
    """Build the line/version group key used by the grouped split."""
    return (
        df[list(group_columns)]
        .fillna("UNKNOWN")
        .astype(str)
        .agg(" | ".join, axis=1)
    )


def split_by_group(
    df: pd.DataFrame,
    group_columns: tuple[str, ...] = GROUP_COLUMNS,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Split rows by line/version group so no group leaks between splits."""
    if abs(train_size + val_size + test_size - 1.0) > 1e-9:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    split_df = df.copy()
    split_df["grupo"] = make_group_key(split_df, group_columns)
    groups = split_df["grupo"].unique()

    first_split = GroupShuffleSplit(
        n_splits=1, train_size=train_size, random_state=random_state
    )
    train_idx, temp_idx = next(first_split.split(groups, groups=groups))
    train_groups = set(groups[train_idx])
    temp_groups = groups[temp_idx]

    second_split = GroupShuffleSplit(
        n_splits=1,
        train_size=val_size / (val_size + test_size),
        random_state=random_state,
    )
    val_idx, test_idx = next(second_split.split(temp_groups, groups=temp_groups))
    val_groups = set(temp_groups[val_idx])
    test_groups = set(temp_groups[test_idx])

    if not (
        train_groups.isdisjoint(val_groups)
        and train_groups.isdisjoint(test_groups)
        and val_groups.isdisjoint(test_groups)
    ):
        raise RuntimeError("Group leakage detected while building the split")

    split_df["split"] = np.select(
        [
            split_df["grupo"].isin(train_groups),
            split_df["grupo"].isin(val_groups),
        ],
        ["train", "val"],
        default="test",
    )

    split_info: dict[str, Any] = {
        "method": "grouped",
        "group_columns": list(group_columns),
        "random_state": random_state,
        "target_group_shares": {
            "train": train_size,
            "val": val_size,
            "test": test_size,
        },
        "groups": {
            "total": int(len(groups)),
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "vehicles": {
            split: int(split_df.loc[split_df["split"] == split, "Codigo"].nunique())
            for split in ("train", "val", "test")
        },
        "rows": {
            split: int((split_df["split"] == split).sum())
            for split in ("train", "val", "test")
        },
    }
    return split_df, split_info


def embedding_dim(cardinality: int) -> int:
    """Pick an embedding size from cardinality, capped to limit overfitting."""
    if cardinality <= 4:
        return 2
    if cardinality <= 10:
        return 4
    if cardinality <= 30:
        return 8
    if cardinality <= 100:
        return 12
    return 16


def fit_category_mappings(
    train_df: pd.DataFrame,
    categorical_columns: list[str] | None = None,
    min_frequency: int = 5,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, Any]]]:
    """Fit category-to-index mappings on train vehicles.

    Categories with fewer than ``min_frequency`` vehicles in train are folded
    into ``OTROS``; ``UNKNOWN`` is reserved for missing values and ``OTROS``
    for unseen categories at inference time.
    """
    columns = categorical_columns if categorical_columns is not None else CATEGORICAL_FEATURES
    vehicle_df = train_df.drop_duplicates(subset="Codigo")
    mappings: dict[str, dict[str, int]] = {}
    stats: dict[str, dict[str, Any]] = {}

    for column in columns:
        values = vehicle_df[column].fillna("UNKNOWN").astype(str)
        counts = values.value_counts()
        rare = set(counts[counts < min_frequency].index)
        grouped = values.where(~values.isin(rare), "OTROS")
        categories = ["UNKNOWN", "OTROS"] + sorted(
            set(grouped.unique()) - {"UNKNOWN", "OTROS"}
        )
        mappings[column] = {category: index for index, category in enumerate(categories)}
        stats[column] = {
            "raw_cardinality": int(counts.size),
            "mapped_cardinality": len(categories),
            "rare_categories": len(rare),
            "otros_vehicle_share": float((grouped == "OTROS").mean()),
        }
    return mappings, stats


def encode_categories(
    df: pd.DataFrame,
    mappings: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Map categorical strings to integer codes; unseen values go to OTROS."""
    encoded = df.copy()
    for column, mapping in mappings.items():
        values = encoded[column].astype("string")
        missing = values.isna()
        codes = values.map(mapping)
        codes = codes.fillna(mapping["OTROS"]).astype("int16")
        codes[missing] = mapping["UNKNOWN"]
        encoded[f"{column}_code"] = codes
    return encoded


def fit_numeric_scaler(
    train_df: pd.DataFrame,
    numeric_columns: list[str] | None = None,
) -> StandardScaler:
    """Fit a StandardScaler on train numeric specifications."""
    columns = numeric_columns if numeric_columns is not None else NUMERIC_FEATURES
    values = train_df[columns].apply(pd.to_numeric, errors="coerce").astype("float64")
    scaler = StandardScaler()
    scaler.fit(values)
    return scaler


def scale_numeric_features(
    df: pd.DataFrame,
    scaler: StandardScaler,
    numeric_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Add standardised numeric columns (zero mean, unit variance)."""
    columns = numeric_columns if numeric_columns is not None else NUMERIC_FEATURES
    scaled = df.copy()
    values = scaled[columns].apply(pd.to_numeric, errors="coerce").astype("float64")
    transformed = scaler.transform(values)
    for index, column in enumerate(columns):
        scaled[f"{column}_scaled"] = transformed[:, index].astype("float32")
    return scaled


def prepare_datasets(
    raw_df: pd.DataFrame,
    min_frequency: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run the full Phase 2 pipeline and return model-ready frames plus metadata."""
    cleaned = clean_categoricals(raw_df)
    long_df = make_long_dataset(cleaned)
    featured = add_engineered_features(long_df)
    split_df, split_info = split_by_group(featured, random_state=random_state)

    train_df = split_df[split_df["split"] == "train"].copy()
    val_df = split_df[split_df["split"] == "val"].copy()
    test_df = split_df[split_df["split"] == "test"].copy()

    mappings, category_stats = fit_category_mappings(
        train_df, min_frequency=min_frequency
    )
    scaler = fit_numeric_scaler(train_df)

    frames = {
        "train": encode_categories(train_df, mappings),
        "val": encode_categories(val_df, mappings),
        "test": encode_categories(test_df, mappings),
    }
    frames = {
        name: scale_numeric_features(frame, scaler)
        for name, frame in frames.items()
    }
    frames = {
        name: frame.drop(
            columns=[column for column in UNUSED_COLUMNS if column in frame.columns]
        )
        for name, frame in frames.items()
    }

    forbidden_in_features = FORBIDDEN_FEATURE_COLUMNS.intersection(NN_FEATURE_COLUMNS)
    if forbidden_in_features:
        raise RuntimeError(f"Forbidden columns in NN features: {forbidden_in_features}")

    counts = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "long_rows": int(len(long_df)),
        "long_vehicles": int(long_df["Codigo"].nunique()),
        "excluded_2018_values": int((raw_df["2018"] > 0).sum()),
        "zero_year_cells_1970_2017": int(
            (raw_df[TRAIN_YEARS].to_numpy() == 0).sum()
        ),
        "train_rows": int(len(frames["train"])),
        "val_rows": int(len(frames["val"])),
        "test_rows": int(len(frames["test"])),
        "train_vehicles": int(frames["train"]["Codigo"].nunique()),
        "val_vehicles": int(frames["val"]["Codigo"].nunique()),
        "test_vehicles": int(frames["test"]["Codigo"].nunique()),
    }

    metadata: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": random_state,
        "target": {
            "name": "precio",
            "unit": "COP",
            "training_column": "precio_millones",
            "training_unit": "millones de COP",
            "transform": TARGET_TRANSFORM,
            "scale_to_cop": 1_000_000,
        },
        "years": {
            "first_model_year": FIRST_MODEL_YEAR,
            "last_model_year": LAST_MODEL_YEAR,
            "used_model_years": [FIRST_MODEL_YEAR, LAST_MODEL_YEAR - 1],
            "excluded_2018": True,
            "reference_year_for_age": REFERENCE_YEAR,
        },
        "split": split_info,
        "grouping": {
            "columns": list(GROUP_COLUMNS),
            "min_frequency": min_frequency,
        },
        "categorical_features": {
            column: {
                "code_column": f"{column}_code",
                "cardinality": len(mappings[column]),
                "embedding_dim": embedding_dim(len(mappings[column])),
                "stats": category_stats[column],
                "mapping": mappings[column],
            }
            for column in CATEGORICAL_FEATURES
        },
        "numeric_features": NUMERIC_FEATURES,
        "numeric_scaled_features": NUMERIC_SCALED_COLUMNS,
        "ordinal_features": ORDINAL_FEATURES,
        "binary_features": BINARY_FEATURES,
        "zero_indicator_features": ZERO_INDICATORS,
        "nn_feature_columns": NN_FEATURE_COLUMNS,
        "lgbm_feature_columns": LGBM_FEATURE_COLUMNS,
        "scaler": {
            "name": "StandardScaler",
            "mean": dict(zip(NUMERIC_FEATURES, scaler.mean_.tolist())),
            "scale": dict(zip(NUMERIC_FEATURES, scaler.scale_.tolist())),
        },
        "counts": counts,
        "dropped_columns": UNUSED_COLUMNS,
        "files": {
            "train": "data/processed/train.parquet",
            "val": "data/processed/val.parquet",
            "test": "data/processed/test.parquet",
            "metadata": "data/processed/preprocessing_metadata.json",
        },
    }
    return frames, metadata


def save_datasets(
    frames: dict[str, pd.DataFrame],
    metadata: dict[str, Any],
    output_dir: str | Path = PROCESSED_DIR,
) -> None:
    """Persist the processed splits and the preprocessing metadata."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        frames[name].to_parquet(destination / f"{name}.parquet", index=False)
    metadata_path = destination / "preprocessing_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
