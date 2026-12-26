# API de predicción de depósitos a plazo - Bank Marketing

API REST desarrollada con FastAPI que expone una red neuronal (MLP, TensorFlow/Keras) entrenada con el dataset
[Bank Marketing de UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing). A partir de los datos del contexto
de la campaña y del cliente, disponibles antes de la llamada, devuelve la probabilidad de que el cliente contrate un
depósito a plazo.

## Contenido de la carpeta

```
api/
├── app.py              # API (FastAPI)
├── preprocessing.py    # preprocesado compartido con el entrenamiento (tratamiento de pdays)
├── requirements.txt    # dependencias con sus versiones
├── README.md
└── models/
    ├── bank_marketing_mlp.keras             # red neuronal
    ├── bank_marketing_preprocessor.joblib   # escalado y One-Hot ajustados con los datos de entrenamiento
    └── model_card.json                      # variables, umbral, métricas y versiones
```

## Instalación y ejecución

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Una vez arrancada, la documentación interactiva (Swagger) está en <http://localhost:8000/docs>.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Comprobación de disponibilidad. |
| `GET` | `/model-info` | Variables requeridas, umbral de decisión, métricas y versiones del modelo. |
| `POST` | `/predict` | Predicción para un cliente. |

### POST /predict

El cuerpo de la petición es un JSON con las siguientes variables, que son obligatorias para el modelo desplegado
(MLP reducida con 7 variables):

| Variable | Descripción | Valores permitidos / rango observado |
|---|---|---|
| `nr_employed` | Número de empleados (trimestral, en miles) | 4963.6 - 5228.1 |
| `emp_var_rate` | Tasa de variación del empleo (trimestral) | -3.4 - 1.4 |
| `poutcome` | Resultado de la campaña anterior | `failure`, `nonexistent`, `success` |
| `cons_conf_idx` | Índice de confianza del consumidor (mensual) | -50.8 - -26.9 |
| `month` | Mes del contacto | `mar`, `apr`, `may`, `jun`, `jul`, `aug`, `sep`, `oct`, `nov`, `dec` |
| `cons_price_idx` | Índice de precios al consumidor (mensual) | 92.201 - 94.767 |
| `contact` | Tipo de comunicación | `cellular`, `telephone` |

El esquema acepta además el resto de variables del dataset original (`age`, `job`, `marital`, `education`, `default`,
`housing`, `loan`, `day_of_week`, `campaign`, `pdays`, `previous`), pero el modelo desplegado no las utiliza y se ignoran.
Si falta alguna variable obligatoria, un valor no es válido o se envía un campo que no pertenece al esquema (por ejemplo
`duration` o `euribor3m`), la API responde con un error `422`.

**Ejemplo de petición**

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"nr_employed": 5228.1, "emp_var_rate": 1.4, "poutcome": "nonexistent", "cons_conf_idx": -41.8, "month": "jun", "cons_price_idx": 94.465, "contact": "telephone"}'
```

**Ejemplo de respuesta**

```json
{
  "probability": 0.24992,
  "prediction": "no",
  "threshold": 0.6544,
  "version": "1.0.0"
}
```

- `probability`: probabilidad estimada de que el cliente contrate el depósito.
- `prediction`: `yes` si la probabilidad es mayor o igual que el umbral (`threshold`), y `no` en caso contrario.
- `threshold`: umbral de decisión, elegido en validación maximizando el F1 de la clase `yes`.

## Modelo

Red neuronal de tipo perceptrón multicapa: `Dense(64, ReLU) - Dropout(0.2) - Dense(32, ReLU) - Dropout(0.2) - Dense(1, Sigmoid)`,
entrenada con pesos de clase balanceados para compensar que solo un 11 % de los clientes contrata el depósito.
Sus métricas en el conjunto de test pueden consultarse en `GET /model-info`.

## Limitaciones

- Los datos proceden de un banco portugués (2008-2010), por lo que el modelo no debe usarse en otros contextos sin reentrenar.
- Buena parte de la capacidad predictiva procede de variables macroeconómicas, iguales para todos los clientes contactados en el
  mismo periodo. Los valores que se envíen deben corresponder al momento de la campaña.
- Las probabilidades no están calibradas (se entrenó con pesos de clase): sirven para ordenar clientes, no como probabilidad real.
- El resto de limitaciones (por ejemplo, la validez en el tiempo) se discuten en el apartado 14 del cuaderno.
