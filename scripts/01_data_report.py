#!/usr/bin/env python3
"""Phase 1: inspect the raw Fasecolda export and write a diagnostic report.

Run from the project root:
    python scripts/01_data_report.py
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

from src.data import RAW_CSV, YEAR_COLUMNS, load_raw_data

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "01_data_report.txt"
LINE_WIDTH = 98

# Columns used to characterise cardinality and data quality in Phase 1.
CARDINALITY_COLUMNS = [
    "Marca",
    "Referencia1",
    "Referencia2",
    "Referencia3",
    "Clase",
    "Combustible",
    "Transmision",
    "TipoCaja",
    "Nacionalidad",
    "Novedad",
    "Servicio",
    "Estado",
    "AireAcondicionado",
    "IdServicio",
]

NUMERIC_SPEC_COLUMNS = [
    "Cilindraje",
    "Potencia",
    "Peso",
    "Ejes",
    "Puertas",
    "CapacidadPasajeros",
    "CapacidadCarga",
]

PRICE_PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def section(title: str) -> list[str]:
    """Return report lines for a top-level section heading."""
    return ["", "=" * LINE_WIDTH, title, "=" * LINE_WIDTH]


def fmt_int(value: int | float) -> str:
    """Format a number with thousands separators."""
    return f"{int(value):,}"


def fmt_money(value: float) -> str:
    """Format a price-like value with thousands separators and 2 decimals."""
    return f"{value:,.2f}"


def describe_positive(values: np.ndarray) -> list[str]:
    """Describe the distribution of strictly positive values."""
    percentiles = np.percentile(values, PRICE_PERCENTILES)
    pairs = zip(["min", "p1", "p5", "p25", "median", "p75", "p95", "p99", "max"], percentiles)
    return [f"  {label:<8}: {fmt_money(value)}" for label, value in pairs]


def wrap_list(items: list[str], width: int = LINE_WIDTH - 2) -> list[str]:
    """Wrap a list of short strings into indented lines."""
    lines: list[str] = []
    current = "  "
    for item in items:
        piece = f"{item}, "
        if len(current) + len(piece) > width:
            lines.append(current.rstrip(", "))
            current = "  "
        current += piece
    if current.strip(", "):
        lines.append(current.rstrip(", "))
    return lines


def main() -> None:
    """Build the Phase 1 report, save it, and print it."""
    df = load_raw_data()
    report: list[str] = [
        "=" * LINE_WIDTH,
        "FASECOLDA - PHASE 1 DATA REPORT",
        "=" * LINE_WIDTH,
        f"Source file    : {RAW_CSV.relative_to(PROJECT_ROOT)}",
        f"Generated at   : {datetime.now().isoformat(timespec='seconds')}",
        f"Shape          : {fmt_int(df.shape[0])} rows x {fmt_int(df.shape[1])} columns",
        f"Memory (deep)  : {df.memory_usage(deep=True).sum() / 1024**2:,.2f} MiB",
    ]

    # ------------------------------------------------------------------ 1. columns
    report += section("1. EXACT COLUMN NAMES (in order)")
    report.append(", ".join(df.columns))
    odd_names = [name for name in df.columns if name != name.strip()]
    report.append(
        f"Columns with leading/trailing whitespace: {odd_names if odd_names else 'none'}"
    )

    # ------------------------------------------------------------------ 2. dtypes
    report += section("2. DTYPES")
    dtype_str = df.dtypes.astype(str)
    for dtype_name, columns in dtype_str.groupby(dtype_str):
        report.append(f"{dtype_name:<8} ({len(columns):>2} columns): {', '.join(columns.index)}")

    # ------------------------------------------------------------------ 3. head
    report += section("3. HEAD (first 3 rows, transposed)")
    report.append(df.head(3).T.to_string())

    # ------------------------------------------------------------------ 4. nulls
    report += section("4. MISSING VALUES PER COLUMN")
    nulls = df.isna().sum()
    cols_with_nulls = nulls[nulls > 0].sort_values(ascending=False)
    zero_null_cols = nulls[nulls == 0].index.tolist()
    if cols_with_nulls.empty:
        report.append("No missing values found.")
    else:
        report.append(f"{'column':<22}{'nulls':>8}{'pct':>10}")
        for column, count in cols_with_nulls.items():
            report.append(f"{column:<22}{fmt_int(count):>8}{count / len(df) * 100:>9.2f}%")
    report.append("")
    report.append(f"Columns with zero nulls ({len(zero_null_cols)}):")
    report += wrap_list(zero_null_cols)
    fully_empty = nulls[nulls == len(df)].index.tolist()
    report.append(f"Fully empty columns: {fully_empty if fully_empty else 'none'}")

    # ------------------------------------------------------------------ 5. cardinality
    report += section("5. CARDINALITY OF CATEGORICAL VARIABLES")
    for column in CARDINALITY_COLUMNS:
        if column not in df.columns:
            report.append(f"{column:<20}: COLUMN NOT FOUND")
            continue
        value_counts = df[column].value_counts(dropna=False)
        top = ", ".join(
            f"{value!r}={fmt_int(count)}" for value, count in value_counts.head(3).items()
        )
        report.append(
            f"{column:<20}: {fmt_int(value_counts.size):>6} unique | {fmt_int(nulls[column]):>6} null | top: {top}"
        )

    # ------------------------------------------------------------------ 6. prices
    report += section("6. PRICE COLUMNS (model years 1970-2018)")
    year_cols = [column for column in YEAR_COLUMNS if column in df.columns]
    missing_years = [column for column in YEAR_COLUMNS if column not in df.columns]
    report.append(f"Year columns found   : {len(year_cols)} / {len(YEAR_COLUMNS)}")
    report.append(f"Year columns missing : {missing_years if missing_years else 'none'}")

    price_df = df[year_cols].apply(pd.to_numeric, errors="coerce")
    flat = price_df.to_numpy(dtype="float64").ravel()
    total_cells = int(flat.size)
    n_nan = int(np.isnan(flat).sum())
    valid = flat[~np.isnan(flat)]
    n_zero = int((valid == 0).sum())
    n_negative = int((valid < 0).sum())
    positive = valid[valid > 0]

    report.append("")
    report.append(f"Total year cells     : {fmt_int(total_cells)}")
    report.append(f"  null cells         : {fmt_int(n_nan)}")
    report.append(f"  zero cells         : {fmt_int(n_zero)} ({n_zero / total_cells * 100:.2f}% of all cells)")
    report.append(f"  negative cells     : {fmt_int(n_negative)}")
    report.append(f"  positive cells     : {fmt_int(positive.size)} ({positive.size / total_cells * 100:.2f}% of all cells)")

    report.append("")
    report.append("Distribution of STRICTLY POSITIVE prices (units as stored):")
    report.append(f"  count   : {fmt_int(positive.size)}")
    report.append(f"  mean    : {fmt_money(positive.mean())}")
    report += describe_positive(positive)
    report.append(f"  IQR     : {fmt_money(np.percentile(positive, 75) - np.percentile(positive, 25))}")
    p99 = float(np.percentile(positive, 99))
    report.append(f"  values > p99 ({fmt_money(p99)}): {fmt_int(int((positive > p99).sum()))}")
    zeros_per_vehicle = (price_df.fillna(0) <= 0).all(axis=1)
    report.append(f"  vehicles with no positive price in any year: {fmt_int(int(zeros_per_vehicle.sum()))}")

    report.append("")
    report.append("Non-zero values per model year (count):")
    per_year = (price_df > 0).sum()
    items = [f"{column}={fmt_int(int(per_year[column]))}" for column in year_cols]
    for start in range(0, len(items), 7):
        report.append("  " + " | ".join(items[start : start + 7]))

    report.append("")
    report.append("Top 10 highest positive prices:")
    long_prices = (
        price_df.where(price_df > 0)
        .stack()
        .rename("precio")
        .reset_index()
        .rename(columns={"level_0": "row", "level_1": "year"})
    )
    top10 = long_prices.nlargest(10, "precio").merge(
        df[["Codigo", "Marca", "Clase", "Referencia1", "Referencia2", "Novedad"]],
        left_on="row",
        right_index=True,
    )
    for _, row in top10.iterrows():
        report.append(
            f"  {fmt_money(row['precio']):>14} | {row['year']} | {row['Marca']} / "
            f"{row['Clase']} / {row['Referencia1']} {row['Referencia2']} | codigo={row['Codigo']}"
        )

    report.append("")
    report.append("Auxiliary columns excluded from modelling by the brief:")
    for column in ("Bcpp", "Importado"):
        if column not in df.columns:
            report.append(f"  {column}: NOT FOUND")
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if column == "Importado":
            counts = numeric.value_counts(dropna=False).to_dict()
            report.append(f"  {column}: nulls={fmt_int(int(numeric.isna().sum()))}, values={counts}")
        else:
            report.append(
                f"  {column}: nulls={fmt_int(int(numeric.isna().sum()))}, zeros={fmt_int(int((numeric == 0).sum()))}, "
                f"min={fmt_money(numeric.min())}, median={fmt_money(numeric.median())}, max={fmt_money(numeric.max())}"
            )
    if {"Bcpp", "2018"}.issubset(df.columns):
        mask = (pd.to_numeric(df["Bcpp"], errors="coerce") > 0) & (
            pd.to_numeric(df["2018"], errors="coerce") > 0
        )
        corr = pd.to_numeric(df.loc[mask, "Bcpp"]).corr(pd.to_numeric(df.loc[mask, "2018"]))
        report.append(f"  correlation(Bcpp, '2018') on positive pairs: {corr:.4f} (n={fmt_int(int(mask.sum()))})")

    # ------------------------------------------------------------------ 7. codigo
    report += section("7. VEHICLE IDENTIFIER (Codigo) AND ROW MULTIPLICITY")
    code_counts = df["Codigo"].value_counts(dropna=False)
    length_counts = df["Codigo"].astype("string").str.len().value_counts().sort_index()
    report.append(f"Rows                    : {fmt_int(len(df))}")
    report.append(f"Unique Codigo values    : {fmt_int(code_counts.size)}")
    report.append("Codigo string lengths   : " + ", ".join(f"{int(k)} chars={fmt_int(v)}" for k, v in length_counts.items()))
    multi = code_counts[code_counts > 1]
    report.append(f"Codes with multiple rows: {fmt_int(multi.size)} ({multi.sum() / len(df) * 100:.2f}% of rows)")
    report.append("Rows-per-code distribution (only codes with >1 row):")
    multi_dist = multi.value_counts().sort_index()
    report.append("  " + ", ".join(f"{int(k)} rows={fmt_int(v)}" for k, v in multi_dist.items()))
    report.append("Top 5 codes by row count:")
    for code, count in code_counts.head(5).items():
        sample = df[df["Codigo"] == code].iloc[0]
        report.append(
            f"  {code}: {fmt_int(count)} rows | {sample['Marca']} / {sample['Clase']} / {sample['Referencia1']}"
        )
    nov_per_code = df.groupby("Codigo", dropna=False)["Novedad"].nunique()
    report.append(f"Codes with more than one Novedad value: {fmt_int(int((nov_per_code > 1).sum()))}")
    report.append(f"Exact duplicate rows (all columns): {fmt_int(int(df.duplicated().sum()))}")
    without_code = df.drop(columns=["Codigo"]).duplicated().sum()
    report.append(f"Duplicate rows ignoring Codigo: {fmt_int(int(without_code))}")
    report.append("")
    report.append("Repeated line/version groups (potential leakage if split only by Codigo):")
    for key in (["Marca"], ["Marca", "Referencia1"], ["Marca", "Referencia1", "Referencia2"]):
        group_sizes = df.groupby(key, dropna=False).size()
        report.append(
            f"  {' + '.join(key):<48}: {fmt_int(len(group_sizes)):>6} groups | "
            f"{fmt_int(int((group_sizes > 1).sum())):>6} with >1 code | max {fmt_int(int(group_sizes.max()))} codes"
        )

    # ------------------------------------------------------------------ 8. numeric sanity
    report += section("8. NUMERIC SPECIFICATION SANITY CHECK")
    report.append(f"{'column':<20}{'nulls':>8}{'zeros':>8}{'min':>14}{'median':>14}{'max':>16}")
    for column in NUMERIC_SPEC_COLUMNS:
        if column not in df.columns:
            report.append(f"{column:<20} NOT FOUND")
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        report.append(
            f"{column:<20}{fmt_int(int(numeric.isna().sum())):>8}{fmt_int(int((numeric == 0).sum())):>8}"
            f"{fmt_money(numeric.min()):>14}{fmt_money(numeric.median()):>14}{fmt_money(numeric.max()):>16}"
        )

    # ------------------------------------------------------------------ 9. discrepancies
    report += section("9. DISCREPANCIES / NOTES VS. PROJECT BRIEF")
    median_2018 = pd.to_numeric(df["2018"], errors="coerce")
    median_2018 = median_2018[median_2018 > 0].median()
    notes = [
        "Codigo is stored as an 8-digit zero-padded string; it is loaded with dtype=str to preserve leading zeros.",
        "There is no 'Linea' column. The reference columns are Referencia1, Referencia2 and Referencia3.",
        "Zero values in the 1970-2018 columns mean 'no value recorded for that year', not a real zero price.",
        f"Price units: values are consistent with thousands of COP (2018 median {fmt_money(median_2018)} "
        f"= ~{median_2018 / 1000:.1f} million COP; a 2018 Audi A7 = 359,900 = ~359.9 million COP). "
        "Confirm the unit before training.",
        "Bcpp is a numeric price-like column (not binary); Importado is a binary flag.",
        "HomologoCodigo is completely empty (100% null).",
        "Transmision has 11 non-null values including case variants (4X2/4x2, 6X4/6x4) plus NaN; the brief's es_4x4 rule maps only 4X4 to 1.",
        "Combustible has five codes (GSL, DSL, GAS, ELT, HBD), not only gasoline/diesel.",
        "Nacionalidad has missing values and 20+ codes, including 'RUS', 'COL', 'CHI', 'JAP', 'ALE', 'KOR'.",
        "Some categorical columns may need an explicit 'UNKNOWN' bucket in Phase 2.",
    ]
    report += [f"- {note}" for note in notes]

    report += section("10. CRITICAL FINDING: THE '2018' COLUMN IS NOT A NORMAL MODEL YEAR")
    pos_mask = df[year_cols] > 0
    pre_2018_cols = [column for column in year_cols if int(column) < 2018]
    old_cols = [column for column in year_cols if int(column) < 2000]
    n_2018 = int((df["2018"] > 0).sum())
    n_2017_zero_with_2018 = int(((df["2017"] == 0) & (df["2018"] > 0)).sum())
    old_mask = pos_mask[old_cols].any(axis=1)
    n_old = int(old_mask.sum())
    n_old_with_2018 = int((old_mask & (df["2018"] > 0)).sum())
    n_only_2018 = int((pos_mask.sum(axis=1) == 1).sum())
    n_with_pre_2018 = int((pos_mask[pre_2018_cols].sum(axis=1) > 0).sum())
    ratio = (df["Bcpp"] / df["2018"]).replace([np.inf, -np.inf], np.nan)
    ratio_p1, ratio_median, ratio_p99 = np.nanpercentile(ratio, [1, 50, 99])
    corr_bcpp_2018 = float(
        pd.to_numeric(df["Bcpp"], errors="coerce").corr(pd.to_numeric(df["2018"], errors="coerce"))
    )
    report.append(f"- All {fmt_int(n_2018)} / {fmt_int(len(df))} rows have a positive 2018 value.")
    report.append(f"- {fmt_int(n_2017_zero_with_2018)} rows have 2018 > 0 while 2017 == 0.")
    report.append(
        f"- {fmt_int(n_old)} rows have some value in 1970-1999; {fmt_int(n_old_with_2018)} of them also have 2018 > 0."
    )
    report.append(
        f"- Only {fmt_int(n_only_2018)} rows have 2018 as their only positive year; "
        f"{fmt_int(n_with_pre_2018)} rows have at least one 1970-2017 value."
    )
    report.append(
        f"- Bcpp / 2018 ratio: p1={ratio_p1:.4f}, median={ratio_median:.4f}, p99={ratio_p99:.4f}; "
        f"corr(Bcpp, 2018)={corr_bcpp_2018:.4f}."
    )
    report.append("- Bcpp is documented externally (Verifik Fasecolda API) as 'precio comercial base'.")
    report.append("- Examples (value units as stored):")
    report.append("    TOYOTA COROLLA [6] 1.3L : 1987=2,500 ... 1991=3,300; 2018=23,800; Bcpp=29,800")
    report.append("    FORD MUSTANG [3] COUPE  : 1979=3,400, 1980=3,700, 1981=4,000; 2018=55,400; Bcpp=69,300")
    report.append("    DODGE D600 (bus)        : 1970=4,000 ... 1990=16,200; 2018=79,500; Bcpp=91,400")
    report.append("- Most likely interpretation: 2018 behaves as the CURRENT commercial value of each reference;")
    report.append("  the 1970-2017 columns hold historical values (model-year or valuation-year semantics; to confirm).")
    report.append("  Melting 2018 as año_modelo would create a fake 2018 model-year observation for every vehicle.")
    report.append(
        f"- Price scale: values are thousands of COP (median positive 2018 value {fmt_money(median_2018)} "
        f"= ~{median_2018 / 1000:.1f} million COP)."
    )

    report += section("11. DECISIONS NEEDED BEFORE PHASE 2")
    report.append("1. Target definition. The brief says melt 1970-2018 as model years, but 2018 is universal.")
    report.append("   Options: (A) follow the brief literally; (B) exclude 2018 from the melt and use 1970-2017;")
    report.append("   (C) use 2018 as the current-value target and derive the model year from the row;")
    report.append("   (D) treat all year columns as valuation years and predict the 2018 value.")
    report.append("2. Price unit. Confirm that stored values are thousands of COP and must be multiplied by 1,000.")
    report.append("3. Split. All 12,433 Codigo values are unique, so splitting by Codigo is a random row split.")
    report.append("   The same line/version appears under multiple codes; split by Marca+Referencia1+Referencia2")
    report.append("   (or by a line key) to avoid group leakage.")
    report.append("4. Reference features. Confirm whether 'Linea' means Referencia1 (2,887 values), Referencia2")
    report.append("   (4,853) or the combination of both.")
    report.append("5. Missing numeric specs. Zeros in Peso, Potencia, Cilindraje and Puertas may encode missing data;")
    report.append("   decide whether to impute or keep zero as a valid value.")
    report.append("6. Drop candidates: HomologoCodigo (100% null), Estado (constant 'Activo'), IdServicio (duplicates")
    report.append("   Servicio), Um, and Bcpp/year columns as features (leakage).")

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
