"""API REST para predecir la contratación de un depósito a plazo (Bank Marketing, UCI).

Ejecución:                   uvicorn app:app --host 0.0.0.0 --port 8000
Documentación interactiva:   http://localhost:8000/docs
"""
import json                                  # Lectura de la model card (JSON)
from pathlib import Path                     # Rutas relativas al propio fichero
from typing import Literal, Optional         # Tipado estricto de los campos de entrada

import joblib                                # Carga del preprocesador serializado
import pandas as pd                          # Construcción del DataFrame de entrada
from fastapi import FastAPI, HTTPException   # Framework de la API y errores HTTP
from pydantic import BaseModel, ConfigDict, Field   # Validación y documentación de esquemas
from tensorflow import keras                 # Carga del modelo Keras

from preprocessing import prepare_mlp_frame  # Tratamiento del centinela pdays=999

# --------------------------------------------------------------------------- #
# Carga de artefactos (una sola vez, al arrancar)
# --------------------------------------------------------------------------- #
MODELS_DIR = Path(__file__).resolve().parent / "models"           # Carpeta de artefactos
model = keras.models.load_model(str(MODELS_DIR / "bank_marketing_mlp.keras"))   # Red entrenada
preprocessor = joblib.load(MODELS_DIR / "bank_marketing_preprocessor.joblib")   # ColumnTransformer ajustado
card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8")) # Metadatos del modelo

FEATURES = card["features"]      # variables que necesita el modelo (nombres originales del dataset)
THRESHOLD = card["threshold"]    # umbral de decisión elegido en validation

# Columnas originales del dataset (con puntos) para reconstruir los nombres
ALL_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan", "contact", "month",
    "day_of_week", "campaign", "pdays", "previous", "poutcome",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "nr.employed",
]

# Mapea nombres de la API (con "_") a nombres reales del dataset (con ".")
# p. ej. "emp_var_rate" → "emp.var.rate"
API_TO_COLUMN = {c.replace(".", "_"): c for c in ALL_COLUMNS}

# --------------------------------------------------------------------------- #
# Esquemas de entrada y salida
# --------------------------------------------------------------------------- #
# Literales que restringen los valores válidos de las variables categóricas
Job       = Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                    "self-employed", "services", "student", "technician", "unemployed", "unknown"]
Marital   = Literal["divorced", "married", "single", "unknown"]
Education = Literal["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                    "professional.course", "university.degree", "unknown"]
YesNoUnknown = Literal["no", "yes", "unknown"]
Contact   = Literal["cellular", "telephone"]
Month     = Literal["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri"]
Poutcome  = Literal["failure", "nonexistent", "success"]


class Customer(BaseModel):
    """Datos del cliente y de la campaña disponibles ANTES de la llamada.

    Solo son obligatorias las variables que usa el modelo desplegado (ver /model-info).
    """
    model_config = ConfigDict(extra="forbid")   # Rechaza campos no declarados → evita typos silenciosos

    # Cada campo: tipo + restricciones (ge/le) + descripción mostrada en /docs
    age: Optional[int] = Field(None, ge=16, le=100, description="Edad del cliente")
    job: Optional[Job] = Field(None, description="Tipo de trabajo")
    marital: Optional[Marital] = Field(None, description="Estado civil")
    education: Optional[Education] = Field(None, description="Nivel educativo")
    default: Optional[YesNoUnknown] = Field(None, description="Crédito en impago")
    housing: Optional[YesNoUnknown] = Field(None, description="Hipoteca")
    loan: Optional[YesNoUnknown] = Field(None, description="Préstamo personal")
    contact: Optional[Contact] = Field(None, description="Tipo de comunicación")
    month: Optional[Month] = Field(None, description="Mes del contacto")
    day_of_week: Optional[DayOfWeek] = Field(None, description="Día de la semana del contacto")
    campaign: Optional[int] = Field(None, ge=1, le=100, description="Contactos en esta campaña (incluye el actual)")
    pdays: Optional[int] = Field(None, ge=0, le=999, description="Días desde el último contacto previo (999 = no contactado)")
    previous: Optional[int] = Field(None, ge=0, le=100, description="Contactos previos a esta campaña")
    poutcome: Optional[Poutcome] = Field(None, description="Resultado de la campaña anterior")
    emp_var_rate: Optional[float] = Field(None, description="Tasa de variación del empleo (trimestral)")
    cons_price_idx: Optional[float] = Field(None, description="Índice de precios al consumidor (mensual)")
    cons_conf_idx: Optional[float] = Field(None, description="Índice de confianza del consumidor (mensual)")
    nr_employed: Optional[float] = Field(None, description="Número de empleados (trimestral, en miles)")


class Prediction(BaseModel):
    """Respuesta de la API: probabilidad + etiqueta + umbral + versión."""
    probability: float = Field(..., description="Probabilidad estimada de que el cliente contrate el depósito")
    prediction: Literal["yes", "no"] = Field(..., description="'yes' si la probabilidad alcanza el umbral")
    threshold: float = Field(..., description="Umbral de decisión utilizado")
    version: str = Field(..., description="Versión del modelo")


# --------------------------------------------------------------------------- #
# Aplicación
# --------------------------------------------------------------------------- #
# Crea la app de FastAPI con metadatos que aparecen en /docs
app = FastAPI(
    title="Bank Marketing - Predicción de depósito a plazo",
    version=card["version"],
    description="Red neuronal MLP que estima la probabilidad de que un cliente contrate un depósito a plazo.",
)


@app.get("/health", tags=["Estado"])
def health():
    """Endpoint de salud → útil para monitorización y balanceadores de carga."""
    return {"status": "ok"}


@app.get("/model-info", tags=["Estado"])
def model_info():
    """Devuelve la model card completa: features, umbral, métricas, versiones…"""
    return card


@app.post("/predict", response_model=Prediction, tags=["Predicción"])
def predict(customer: Customer):
    """Recibe los datos del cliente y devuelve la probabilidad y la etiqueta predicha."""

    # Convierte los campos de la API (nombres con "_") a los del dataset (con ".")
    # exclude_none=True → ignora los campos no informados
    data = {API_TO_COLUMN[k]: v for k, v in customer.model_dump(exclude_none=True).items()}

    # Comprueba que estén todas las variables que necesita el modelo
    missing = [f for f in FEATURES if f not in data]
    if missing:
        raise HTTPException(
            status_code=422,                       # 422 = Unprocessable Entity
            detail={"mensaje": "Faltan variables obligatorias para este modelo",
                    "faltan": [m.replace(".", "_") for m in missing]},
        )

    # Construye un DataFrame con una sola fila y solo las features requeridas
    row = pd.DataFrame([{f: data[f] for f in FEATURES}])

    # Aplica el mismo preprocesado que en entrenamiento (centinela + escalado + One-Hot)
    X = preprocessor.transform(prepare_mlp_frame(row)).astype("float32")

    # Predicción: probabilidad de la clase positiva
    probability = float(model.predict(X, verbose=0).ravel()[0])

    # Construye la respuesta aplicando el umbral del modelo
    return Prediction(
        probability=round(probability, 6),
        prediction="yes" if probability >= THRESHOLD else "no",
        threshold=THRESHOLD,
        version=card["version"],
    )
