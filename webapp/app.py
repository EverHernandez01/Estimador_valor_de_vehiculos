#!/usr/bin/env python3
"""Local FastAPI interface for the Fasecolda vehicle-price estimator.

Run from the project root:
    python webapp/app.py
    # open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CATEGORICAL_FEATURES, MIN_PRICE_COP  # noqa: E402
from src.predict import (  # noqa: E402
    describe_predictor,
    load_ensemble,
    load_model,
    predict_prices,
    prepare_input,
)
from webapp.schemas import PredictResponse, VehicleInput  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"

MODEL, CONFIG, METADATA = load_model()
ENSEMBLE = load_ensemble()
PREDICTOR_KEY = "ensemble" if ENSEMBLE is not None else "nn"

FEATURE_LABELS = {
    "marca": "Marca",
    "linea": "Línea",
    "version": "Versión",
    "clase": "Clase",
    "combustible": "Combustible",
    "tipo_caja": "Tipo de caja",
    "nacionalidad": "Nacionalidad",
    "servicio": "Servicio",
    "traccion": "Tracción",
    "novedad": "Novedad",
}
LABELS: dict[str, dict[str, str]] = {
    "combustible": {
        "GSL": "Gasolina",
        "DSL": "Diésel",
        "GAS": "Gas",
        "ELT": "Eléctrico",
        "HBD": "Híbrido",
    },
    "tipo_caja": {"MT": "Mecánica (MT)", "AT": "Automática (AT)", "TP": "TP"},
    "servicio": {"Particular": "Particular", "Publico": "Público"},
    "novedad": {"N": "N — reciente", "M": "M — intermedio", "A": "A — antiguo"},
}
DEFAULTS: dict[str, Any] = {
    "Marca": "CHEVROLET",
    "Referencia1": "SPARK [2]",
    "Referencia2": "1.0",
    "Clase": "AUTOMOVIL",
    "año_modelo": 2010,
    "Cilindraje": 1000,
    "Potencia": 68,
    "Peso": 900,
    "Combustible": "GSL",
    "Transmision": "4X2",
    "TipoCaja": "MT",
    "Nacionalidad": "COL",
    "CapacidadPasajeros": 5,
    "CapacidadCarga": 0,
    "Ejes": 2,
    "Puertas": 5,
    "AireAcondicionado": 1,
    "Importado": 0,
    "Servicio": "Particular",
    "Novedad": "M",
    "PesoCategoria": 1,
}
PESO_CATEGORIES = ["0", "1", "2"]


def build_options() -> dict[str, list[str]]:
    """Build form suggestions from the trained category mappings."""
    options: dict[str, list[str]] = {}
    for column in CATEGORICAL_FEATURES:
        mapping = METADATA["categorical_features"][column]["mapping"]
        options[column] = sorted(
            value for value in mapping if value not in {"UNKNOWN", "OTROS"}
        )
    return options


OPTIONS = build_options()


def format_cop(value: float) -> str:
    """Format a COP amount with Colombian thousands separators."""
    return "$ " + f"{value:,.0f}".replace(",", ".")


def format_millions(value: float) -> str:
    """Format a COP amount in millions with a Spanish decimal comma."""
    formatted = (
        f"{value / 1_000_000:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    )
    return f"$ {formatted}M"


def load_metrics() -> dict[str, Any]:
    """Load the test metrics for the UI badges, with a safe fallback."""
    if METRICS_PATH.exists():
        payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        nn = payload.get(PREDICTOR_KEY, payload["nn"])
        test = payload.get("test", {})
        median = float(test.get("median_price_cop", 0.0))
        mae = float(nn["mae_cop"])
        return {
            "mae_cop": mae,
            "rmse_cop": float(nn["rmse_cop"]),
            "mape_pct": float(nn["mape_pct"]),
            "r2": float(nn["r2"]),
            "median_price_cop": median,
            "mae_formatted": format_cop(mae),
            "rmse_formatted": format_cop(float(nn["rmse_cop"])),
            "mae_pct_median": (mae / median * 100) if median else None,
        }
    mae = float(CONFIG.get("best_val_mae_cop", 0.0))
    rmse = float(CONFIG.get("best_val_rmse_cop", 0.0))
    if not mae and "best_val_mae_millones" in CONFIG:
        mae = float(CONFIG["best_val_mae_millones"]) * 1_000_000
        rmse = float(CONFIG.get("best_val_rmse_millones", 0.0)) * 1_000_000
    return {
        "mae_cop": mae,
        "rmse_cop": rmse,
        "mape_pct": float(CONFIG.get("best_val_mape", 0.0)),
        "r2": 0.0,
        "median_price_cop": 0.0,
        "mae_formatted": format_cop(mae),
        "rmse_formatted": format_cop(rmse),
        "mae_pct_median": None,
    }


TEST_METRICS = load_metrics()


def describe_model_es() -> str:
    """Spanish model description for the page footer."""
    hidden = CONFIG["hidden_dims"]
    layers = (
        f"{len(hidden)} capas ocultas de {hidden[0]}"
        if len(set(hidden)) == 1
        else f"capas ocultas {'-'.join(str(width) for width in hidden)}"
    )
    residual = " residual" if CONFIG.get("residual", False) else ""
    mlp = f"MLP{residual} con embeddings y {layers}"
    if ENSEMBLE is None:
        return mlp
    weights = ENSEMBLE[1]["weights"]
    return (
        f"ensamble de un {mlp} (peso {weights['nn']:.2f}), LightGBM sobre log "
        f"(peso {weights['lightgbm_log']:.2f}) y LightGBM con pérdida L1 "
        f"(peso {weights['lightgbm_l1']:.2f})"
    ).replace(".", ",")


MODEL_DESCRIPTION = describe_model_es()


def _text(form: Any, name: str, default: str = "") -> str:
    """Read a trimmed text value from a form."""
    value = form.get(name)
    if value is None:
        return default
    return str(value).strip()


def _number(form: Any, name: str, default: float = 0.0) -> float:
    """Read a numeric value from a form, raising a friendly error."""
    raw = _text(form, name, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"El campo «{name}» debe ser numérico.") from exc


def parse_form(form: Any) -> dict[str, Any]:
    """Convert the HTML form into the raw vehicle payload used by the model."""
    payload: dict[str, Any] = {
        "Marca": _text(form, "Marca"),
        "Referencia1": _text(form, "Referencia1"),
        "Referencia2": _text(form, "Referencia2", "UNKNOWN") or "UNKNOWN",
        "Clase": _text(form, "Clase", "UNKNOWN") or "UNKNOWN",
        "año_modelo": int(_number(form, "año_modelo", 0)),
        "Cilindraje": _number(form, "Cilindraje", 0),
        "Potencia": _number(form, "Potencia", 0),
        "Peso": _number(form, "Peso", 0),
        "Combustible": _text(form, "Combustible", "UNKNOWN") or "UNKNOWN",
        "Transmision": _text(form, "Transmision", "UNKNOWN") or "UNKNOWN",
        "TipoCaja": _text(form, "TipoCaja", "UNKNOWN") or "UNKNOWN",
        "Nacionalidad": _text(form, "Nacionalidad", "UNKNOWN") or "UNKNOWN",
        "CapacidadPasajeros": _number(form, "CapacidadPasajeros", 0),
        "CapacidadCarga": _number(form, "CapacidadCarga", 0),
        "Ejes": _number(form, "Ejes", 0),
        "Puertas": _number(form, "Puertas", 0),
        "AireAcondicionado": 1 if form.get("aire_acondicionado") else 0,
        "Importado": 1 if form.get("importado") else 0,
        "Servicio": _text(form, "Servicio", "Particular") or "Particular",
        "Novedad": _text(form, "Novedad", "M") or "M",
        "PesoCategoria": int(_number(form, "PesoCategoria", 0)),
    }
    if not payload["Marca"]:
        raise ValueError("La marca es obligatoria.")
    if not payload["Referencia1"]:
        raise ValueError("La línea (Referencia1) es obligatoria.")
    if not 1970 <= payload["año_modelo"] <= 2017:
        raise ValueError("El año-modelo debe estar entre 1970 y 2017.")
    return payload


def run_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the shared preprocessing + model and build the UI result."""
    input_frame = pd.DataFrame([payload])
    prepared, report = prepare_input(input_frame, METADATA)
    prediction_m = float(predict_prices(MODEL, prepared, CONFIG, ENSEMBLE)[0])
    raw_cop = prediction_m * 1_000_000
    final_cop = max(raw_cop, MIN_PRICE_COP)

    mae = float(TEST_METRICS["mae_cop"])
    range_low = max(MIN_PRICE_COP, final_cop - mae)
    range_high = final_cop + mae

    warnings: list[str] = []
    for column, values in report["unseen_categories"].items():
        label = FEATURE_LABELS.get(column, column)
        detail = ", ".join(f"{value} ({count})" for value, count in values.items())
        warnings.append(
            f"{label}: {detail}. Se usó «OTROS»; la estimación puede ser menos precisa."
        )
    if report["missing_optional"]:
        warnings.append(
            "Se usaron valores por defecto para: "
            + ", ".join(report["missing_optional"])
            + "."
        )
    if report["out_of_range_years"]:
        warnings.append(
            "Año-modelo fuera del rango 1970-2017: "
            + ", ".join(str(year) for year in report["out_of_range_years"])
            + "."
        )
    if raw_cop < MIN_PRICE_COP:
        warnings.append(
            f"La salida lineal fue {format_cop(raw_cop)}; se aplicó el piso de "
            f"{format_cop(MIN_PRICE_COP)}."
        )

    return {
        "prediction_cop": final_cop,
        "prediction_millions": final_cop / 1_000_000,
        "prediction_formatted": format_cop(final_cop),
        "prediction_millions_formatted": format_millions(final_cop),
        "raw_prediction_cop": raw_cop,
        "raw_prediction_formatted": format_cop(raw_cop),
        "range_low_cop": range_low,
        "range_high_cop": range_high,
        "range_formatted": f"{format_cop(range_low)} – {format_cop(range_high)}",
        "floored": bool(raw_cop < MIN_PRICE_COP),
        "warnings": warnings,
        "mae_cop": mae,
        "mae_formatted": TEST_METRICS["mae_formatted"],
        "rmse_cop": TEST_METRICS["rmse_cop"],
        "rmse_formatted": TEST_METRICS["rmse_formatted"],
        "mape_pct": TEST_METRICS["mape_pct"],
        "r2": TEST_METRICS["r2"],
        "mae_pct_median": TEST_METRICS["mae_pct_median"],
        "model": PREDICTOR_KEY,
    }


app = FastAPI(title="Estimador de Valor Fasecolda", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def render(
    request: Request,
    values: dict[str, Any],
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> HTMLResponse:
    """Render the single-page estimator."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "options": OPTIONS,
            "labels": LABELS,
            "values": values,
            "result": result,
            "error": error,
            "metrics": TEST_METRICS,
            "model_description": MODEL_DESCRIPTION,
            "peso_categories": PESO_CATEGORIES,
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Render the empty estimator form."""
    return render(request, DEFAULTS)


@app.post("/predict", response_class=HTMLResponse)
async def predict_form(request: Request) -> HTMLResponse:
    """Handle the HTML form and render the estimate."""
    form = await request.form()
    try:
        payload = parse_form(form)
        result = run_prediction(payload)
        return render(request, payload, result=result)
    except ValueError as exc:
        values = dict(DEFAULTS)
        for key in DEFAULTS:
            if key in form:
                values[key] = form.get(key)
        values["AireAcondicionado"] = 1 if form.get("aire_acondicionado") else 0
        values["Importado"] = 1 if form.get("importado") else 0
        return render(request, values, error=str(exc))


@app.post("/api/predict", response_model=PredictResponse)
async def api_predict(data: VehicleInput) -> dict[str, Any]:
    """JSON API for programmatic predictions."""
    payload = data.model_dump(by_alias=True)
    try:
        return run_prediction(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
async def health() -> dict[str, Any]:
    """Simple health check for the local service."""
    return {
        "status": "ok",
        "model": PREDICTOR_KEY,
        "description": describe_predictor(CONFIG, ENSEMBLE),
        "features": len(CONFIG["cat_columns"]) + len(CONFIG["num_columns"]),
        "test_mae_cop": TEST_METRICS["mae_cop"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
