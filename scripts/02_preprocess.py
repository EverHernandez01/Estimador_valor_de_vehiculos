#!/usr/bin/env python3
"""Phase 2: preprocess Fasecolda and persist model-ready train/val/test splits.

Run from the project root:
    python scripts/02_preprocess.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURE_COLUMNS,
    GROUP_COLUMNS,
    LGBM_FEATURE_COLUMNS,
    NN_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    PROCESSED_DIR,
    RANDOM_STATE,
    REFERENCE_YEAR,
    TRAIN_YEARS,
    UNUSED_COLUMNS,
    ZERO_INDICATORS,
    add_engineered_features,
    clean_categoricals,
    load_raw_data,
    make_long_dataset,
    prepare_datasets,
    save_datasets,
)

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "02_preprocessing_report.txt"
LINE_WIDTH = 98
PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]
PERCENTILE_LABELS = ["min", "p1", "p5", "p25", "median", "p75", "p95", "p99", "max"]


def section(title: str) -> list[str]:
    """Return report lines for a top-level section heading."""
    return ["", "=" * LINE_WIDTH, title, "=" * LINE_WIDTH]


def fmt_int(value: int | float) -> str:
    """Format an integer with thousands separators."""
    return f"{int(value):,}"


def fmt_cop(value: float) -> str:
    """Format a COP amount with thousands separators."""
    return f"{value:,.0f}"


def fmt_millions(value: float) -> str:
    """Format a COP amount in millions."""
    return f"{value / 1_000_000:,.2f}M"


def price_stats(series: pd.Series) -> dict[str, float]:
    """Return mean and percentiles for a COP price series."""
    values = series.astype("float64").to_numpy()
    percentiles = np.percentile(values, PERCENTILES)
    stats = {
        label: float(value)
        for label, value in zip(PERCENTILE_LABELS, percentiles)
    }
    stats["mean"] = float(values.mean())
    return stats


def file_size(path: Path) -> str:
    """Format a file size in KiB or MiB."""
    size_kib = path.stat().st_size / 1024
    return f"{size_kib / 1024:.2f} MiB" if size_kib >= 1024 else f"{size_kib:.1f} KiB"


def main() -> None:
    """Run Phase 2, persist the splits, and write the preprocessing report."""
    raw_df = load_raw_data()
    cleaned = clean_categoricals(raw_df)
    long_df = make_long_dataset(cleaned)
    featured = add_engineered_features(long_df)
    frames, metadata = prepare_datasets(raw_df, random_state=RANDOM_STATE)
    save_datasets(frames, metadata)

    report: list[str] = [
        "=" * LINE_WIDTH,
        "FASECOLDA - PHASE 2 PREPROCESSING REPORT",
        "=" * LINE_WIDTH,
        f"Source                 : data/raw/Guia_CSV_251_2.csv",
        f"Generated at           : {datetime.now().isoformat(timespec='seconds')}",
        f"Random seed            : {RANDOM_STATE}",
        f"Target                 : precio in COP (training column: precio_millones)",
        f"Model years used       : {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (2018 excluded by decision)",
        f"Reference year for age : {REFERENCE_YEAR}",
        f"Split method           : grouped by {' + '.join(GROUP_COLUMNS)}",
    ]

    # ------------------------------------------------------------ 1. long dataset
    report += section("1. LONG DATASET (MELT 1970-2017)")
    report.append(f"Raw rows                  : {fmt_int(len(raw_df))}")
    report.append(f"Long rows (positive only): {fmt_int(len(long_df))}")
    report.append(f"Vehicles in long data     : {fmt_int(long_df['Codigo'].nunique())}")
    report.append(
        f"Model years               : {int(long_df['año_modelo'].min())}-"
        f"{int(long_df['año_modelo'].max())} | median {int(long_df['año_modelo'].median())}"
    )
    report.append(f"2018 values excluded      : {fmt_int(int((raw_df['2018'] > 0).sum()))}")
    report.append(
        f"Zero cells 1970-2017     : {fmt_int(int((raw_df[TRAIN_YEARS].to_numpy() == 0).sum()))}"
    )
    dropped_vehicles = int(raw_df["Codigo"].nunique() - long_df["Codigo"].nunique())
    report.append(
        f"Vehicles dropped (only 2018): {fmt_int(dropped_vehicles)} "
        f"(they have no 1970-2017 observation)"
    )

    stats = price_stats(long_df["precio"])
    report.append("")
    report.append("Price distribution (COP):")
    report.append(
        f"  mean={fmt_cop(stats['mean'])} | median={fmt_cop(stats['median'])} | "
        f"p25={fmt_cop(stats['p25'])} | p75={fmt_cop(stats['p75'])}"
    )
    report.append(
        f"  p1={fmt_cop(stats['p1'])} | p5={fmt_cop(stats['p5'])} | "
        f"p95={fmt_cop(stats['p95'])} | p99={fmt_cop(stats['p99'])} | max={fmt_cop(stats['max'])}"
    )
    report.append(
        f"  in millions: mean={fmt_millions(stats['mean'])} | "
        f"median={fmt_millions(stats['median'])} | max={fmt_millions(stats['max'])}"
    )

    report.append("")
    report.append("Top 5 highest prices in the long dataset:")
    top_prices = long_df.nlargest(5, "precio")[
        ["Marca", "Clase", "Referencia1", "Referencia2", "año_modelo", "precio"]
    ]
    for _, row in top_prices.iterrows():
        report.append(
            f"  {fmt_cop(row['precio']):>16} COP | {int(row['año_modelo'])} | "
            f"{row['Marca']} / {row['Clase']} / {row['Referencia1']} {row['Referencia2']}"
        )

    # ------------------------------------------------------------ 2. split
    report += section("2. TRAIN / VALIDATION / TEST SPLIT")
    total_rows = sum(len(frames[name]) for name in ("train", "val", "test"))
    report.append(
        f"Groups: total={fmt_int(metadata['split']['groups']['total'])} | "
        f"train={fmt_int(metadata['split']['groups']['train'])} | "
        f"val={fmt_int(metadata['split']['groups']['val'])} | "
        f"test={fmt_int(metadata['split']['groups']['test'])}"
    )
    report.append("")
    for name in ("train", "val", "test"):
        frame = frames[name]
        split_stats = price_stats(frame["precio"])
        novedad_counts = frame["Novedad"].value_counts()
        novedad_text = ", ".join(
            f"{value}={fmt_int(int(novedad_counts.get(value, 0)))} "
            f"({novedad_counts.get(value, 0) / len(frame) * 100:.1f}%)"
            for value in ("N", "M", "A")
        )
        report.append(
            f"{name:<5}: rows={fmt_int(len(frame))} ({len(frame) / total_rows * 100:.1f}%) | "
            f"vehicles={fmt_int(frame['Codigo'].nunique())} | "
            f"groups={fmt_int(frame['grupo'].nunique())}"
        )
        report.append(
            f"       years: min={int(frame['año_modelo'].min())} | "
            f"median={int(frame['año_modelo'].median())} | max={int(frame['año_modelo'].max())}"
        )
        report.append(
            f"       price: mean={fmt_cop(split_stats['mean'])} | "
            f"median={fmt_cop(split_stats['median'])} | p25={fmt_cop(split_stats['p25'])} | "
            f"p75={fmt_cop(split_stats['p75'])} | max={fmt_cop(split_stats['max'])}"
        )
        report.append(f"       Novedad: {novedad_text}")
        report.append(
            f"       unique Marca={fmt_int(frame['Marca'].nunique())} | "
            f"unique Clase={fmt_int(frame['Clase'].nunique())}"
        )

    # ------------------------------------------------------------ 3. leakage checks
    report += section("3. LEAKAGE CHECKS")
    group_sets = {
        name: set(frames[name]["grupo"]) for name in ("train", "val", "test")
    }
    code_sets = {
        name: set(frames[name]["Codigo"]) for name in ("train", "val", "test")
    }
    line_sets = {
        name: set(
            frames[name]["Marca"].astype(str)
            + " | "
            + frames[name]["Referencia1"].astype(str)
        )
        for name in ("train", "val", "test")
    }
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in pairs:
        report.append(
            f"{left}/{right}: group overlap={fmt_int(len(group_sets[left] & group_sets[right]))} | "
            f"Codigo overlap={fmt_int(len(code_sets[left] & code_sets[right]))} | "
            f"line-only overlap={fmt_int(len(line_sets[left] & line_sets[right]))}"
        )
    report.append(
        "Note: line-only overlap counts Marca+Referencia1 keys shared by different versions; "
        "the chosen group key is stricter (includes Referencia2)."
    )
    forbidden_nn = FORBIDDEN_FEATURE_COLUMNS.intersection(NN_FEATURE_COLUMNS)
    forbidden_lgbm = FORBIDDEN_FEATURE_COLUMNS.intersection(LGBM_FEATURE_COLUMNS)
    report.append(f"Forbidden columns in NN features  : {sorted(forbidden_nn) or 'none'}")
    report.append(f"Forbidden columns in LGBM features: {sorted(forbidden_lgbm) or 'none'}")
    report.append(f"Dropped from processed frames     : {', '.join(UNUSED_COLUMNS)}")
    report.append(
        "Codigo and grupo are kept only as split/audit keys, never as model inputs."
    )

    # ------------------------------------------------------------ 4. categoricals
    report += section("4. CATEGORICAL CARDINALITY AND EMBEDDING PLAN")
    report.append(
        f"{'column':<16}{'raw_card':>10}{'mapped_card':>13}{'rare_cats':>11}"
        f"{'otros_share':>13}{'emb_dim':>9}"
    )
    for column in CATEGORICAL_FEATURES:
        info = metadata["categorical_features"][column]
        stats = info["stats"]
        report.append(
            f"{column:<16}{fmt_int(stats['raw_cardinality']):>10}"
            f"{fmt_int(info['cardinality']):>13}"
            f"{fmt_int(stats['rare_categories']):>11}"
            f"{stats['otros_vehicle_share'] * 100:>12.1f}%"
            f"{info['embedding_dim']:>9}"
        )
    report.append("")
    report.append(
        "Mappings were fitted on TRAIN unique vehicles only. Categories with fewer than "
        f"{metadata['grouping']['min_frequency']} train vehicles are folded into OTROS; "
        "missing values use UNKNOWN and unseen values at inference use OTROS."
    )
    report.append(
        "Referencia1 is treated as the line and Referencia2 as the version; Referencia3 "
        "is kept for traceability but excluded from model features."
    )

    # ------------------------------------------------------------ 5. features
    report += section("5. FEATURE SET")
    embedding_total = sum(
        info["embedding_dim"]
        for info in metadata["categorical_features"].values()
    )
    nn_input_dim = (
        embedding_total
        + len(NUMERIC_FEATURES)
        + len(ORDINAL_FEATURES)
        + len(BINARY_FEATURES)
        + len(ZERO_INDICATORS)
    )
    report.append(f"Categorical embeddings ({len(CATEGORICAL_FEATURES)}):")
    for column in CATEGORICAL_FEATURES:
        info = metadata["categorical_features"][column]
        report.append(
            f"  {column:<16} cardinality={fmt_int(info['cardinality']):>6} | "
            f"embedding_dim={info['embedding_dim']:>3}"
        )
    report.append(f"  total embedding features: {embedding_total}")
    report.append("")
    report.append(f"Standardised numeric features ({len(NUMERIC_FEATURES)}):")
    for column in NUMERIC_FEATURES:
        report.append(
            f"  {column:<22} mean={metadata['scaler']['mean'][column]:>14.4f} | "
            f"scale={metadata['scaler']['scale'][column]:>14.4f}"
        )
    report.append("")
    report.append(f"Ordinal features  ({len(ORDINAL_FEATURES)}): {', '.join(ORDINAL_FEATURES)}")
    report.append(f"Binary features   ({len(BINARY_FEATURES)}): {', '.join(BINARY_FEATURES)}")
    report.append(f"Zero indicators   ({len(ZERO_INDICATORS)}): {', '.join(ZERO_INDICATORS)}")
    report.append("")
    report.append(f"NN input dimension (embeddings + numeric + ordinal + binary + zeros): {nn_input_dim}")
    report.append(f"NN feature columns   : {len(NN_FEATURE_COLUMNS)}")
    report.append(f"LGBM feature columns : {len(LGBM_FEATURE_COLUMNS)}")
    report.append(
        "The NN uses scaled numerics; LightGBM uses the same numeric information unscaled "
        "(trees are invariant to monotonic transformations). Both use the same categorical codes."
    )

    # ------------------------------------------------------------ 6. saved files
    report += section("6. SAVED FILES")
    for name in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{name}.parquet"
        frame = frames[name]
        report.append(
            f"{name:<6}.parquet: {fmt_int(len(frame))} rows x {fmt_int(frame.shape[1])} columns | "
            f"{file_size(path)}"
        )
    metadata_path = PROCESSED_DIR / "preprocessing_metadata.json"
    report.append(f"preprocessing_metadata.json: {file_size(metadata_path)}")
    report.append("")
    report.append("Train dtypes:")
    dtype_counts = frames["train"].dtypes.astype(str).value_counts()
    for dtype_name, count in dtype_counts.items():
        report.append(f"  {dtype_name:<10}: {fmt_int(count)} columns")

    # ------------------------------------------------------------ 7. validation
    report += section("7. FEATURE MATRIX VALIDATION")
    binary_columns = BINARY_FEATURES + ZERO_INDICATORS
    for name in ("train", "val", "test"):
        frame = frames[name]
        missing_features = [
            column for column in NN_FEATURE_COLUMNS if column not in frame.columns
        ]
        nan_in_features = int(frame[NN_FEATURE_COLUMNS].isna().sum().sum())
        invalid_binary = [
            column
            for column in binary_columns
            if not set(frame[column].unique()).issubset({0, 1})
        ]
        invalid_codes = []
        for column, info in metadata["categorical_features"].items():
            code_column = f"{column}_code"
            if (
                frame[code_column].min() < 0
                or frame[code_column].max() >= info["cardinality"]
            ):
                invalid_codes.append(column)
        report.append(
            f"{name:<5}: missing_features={missing_features or 'none'} | "
            f"NaN_in_features={nan_in_features} | invalid_binary={invalid_binary or 'none'} | "
            f"invalid_codes={invalid_codes or 'none'}"
        )
        report.append(
            f"       precio>0={bool((frame['precio'] > 0).all())} | "
            f"precio_millones>0={bool((frame['precio_millones'] > 0).all())} | "
            f"precio=precio_millones*1e6={bool(np.allclose(frame['precio'], frame['precio_millones'] * 1e6))} | "
            f"Codigo 8 digits={bool(frame['Codigo'].str.len().eq(8).all())}"
        )
    report.append(
        f"Frames containing 2018/Bcpp/precio_miles: "
        f"{[c for c in ('2018', 'Bcpp', 'precio_miles') if c in frames['train'].columns] or 'none'}"
    )
    report.append(
        f"Scaler mean finite={all(np.isfinite(list(metadata['scaler']['mean'].values())))} | "
        f"scaler scale finite={all(np.isfinite(list(metadata['scaler']['scale'].values())))}"
    )

    # ------------------------------------------------------------ 8. notes
    report += section("8. DECISIONS AND NOTES")
    notes = [
        "2018 was excluded from the melt because Phase 1 showed it is a current commercial value, not a model year.",
        "The target is precio in COP; precio_millones is stored for numerically stable MSE/Huber training.",
        "StandardScaler was chosen over MinMaxScaler: it centres and scales features for gradient descent and is less sensitive to the heavy-tailed price/spec outliers.",
        "Zeros in Peso, Potencia, Cilindraje, Ejes and Puertas are kept and flagged with binary indicators; CapacidadCarga/CapacidadPasajeros zeros are meaningful and kept as-is.",
        "Rare categories are grouped using TRAIN unique vehicles, not long rows, so a rare vehicle with many model years does not become frequent.",
        "Novedad is represented twice: the requested ordinal (N=2, M=1, A=0) and a low-cardinality embedding.",
        "Transmision keeps a full embedding plus the requested es_4x4 binary, because the data contains 2X1, 6X4, 3X1, 8X4 and other variants.",
        "Bcpp, the original year columns, Codigo and precio_miles are never model inputs; Bcpp and precio_miles were dropped from the processed frames.",
        "The grouped split uses Marca+Referencia1+Referencia2; line-only overlap across splits is reported as a softer leakage diagnostic.",
    ]
    report += [f"- {note}" for note in notes]

    report.append("")
    report.append("=" * LINE_WIDTH)
    report.append("END OF REPORT")
    report.append("=" * LINE_WIDTH)

    text = "\n".join(report) + "\n"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
