"""Pydantic schemas for the local Fasecolda web API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class VehicleInput(BaseModel):
    """Raw vehicle characteristics accepted by the JSON API.

    Field aliases match the raw Fasecolda column names, so the same payload
    can be reused from a CSV or from the HTML form.
    """

    marca: str = Field(..., alias="Marca")
    referencia1: str = Field(..., alias="Referencia1")
    referencia2: str = Field("UNKNOWN", alias="Referencia2")
    clase: str = Field("UNKNOWN", alias="Clase")
    anio_modelo: int = Field(..., ge=1970, le=2017, alias="año_modelo")
    cilindraje: float = Field(0.0, alias="Cilindraje")
    potencia: float = Field(0.0, alias="Potencia")
    peso: float = Field(0.0, alias="Peso")
    combustible: str = Field("UNKNOWN", alias="Combustible")
    transmision: str = Field("UNKNOWN", alias="Transmision")
    tipo_caja: str = Field("UNKNOWN", alias="TipoCaja")
    nacionalidad: str = Field("UNKNOWN", alias="Nacionalidad")
    capacidad_pasajeros: float = Field(0.0, alias="CapacidadPasajeros")
    capacidad_carga: float = Field(0.0, alias="CapacidadCarga")
    ejes: float = Field(0.0, alias="Ejes")
    puertas: float = Field(0.0, alias="Puertas")
    aire_acondicionado: int = Field(0, alias="AireAcondicionado")
    importado: int = Field(0, alias="Importado")
    servicio: str = Field("Particular", alias="Servicio")
    novedad: str = Field("M", alias="Novedad")
    peso_categoria: int = Field(0, alias="PesoCategoria")

    model_config = {"populate_by_name": True}


class PredictResponse(BaseModel):
    """Prediction returned by the JSON API (values in COP)."""

    prediction_cop: float
    prediction_millions: float
    raw_prediction_cop: float
    range_low_cop: float
    range_high_cop: float
    floored: bool
    warnings: list[str]
    mae_cop: float
    rmse_cop: float
    mape_pct: float
    r2: float
    model: str = "nn"
