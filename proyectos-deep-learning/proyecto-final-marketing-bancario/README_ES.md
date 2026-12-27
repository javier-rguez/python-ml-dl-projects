# Bank Marketing Prediction – Deep Learning

🇬🇧 [Read in English](README.md)

## Descripción general

Proyecto final basado en el dataset [Bank Marketing de UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) (campañas de telemarketing de un banco portugués, 2008–2010).

El objetivo es predecir, **antes de realizar la llamada**, si un cliente contratará un depósito a plazo. Por ello se excluye la variable `duration` para evitar data leakage, el desbalanceo de clases (~11 % de positivos) se trata con pesos de clase y un umbral de decisión ajustado en validación, y se comparan un Random Forest y una red neuronal MLP.

El modelo desplegado es una MLP con **7 variables de entrada** (ROC-AUC ≈ 0,816 y F1 ≈ 0,50 en test), servida mediante una API REST.

## Estructura del proyecto

- **notebook/**: Jupyter Notebook con el desarrollo del proyecto, el análisis de datos, el entrenamiento de los modelos y su evaluación.
- **api/**: implementación de la API para servir predicciones con la red neuronal entrenada.

## Componentes de la API

- `app.py`: aplicación de la API (FastAPI).
- `preprocessing.py`: funcionalidad de preprocesado de datos.
- `models/bank_marketing_mlp.keras`: modelo de red neuronal entrenado.
- `models/bank_marketing_preprocessor.joblib`: preprocesador de datos guardado.
- `models/model_card.json`: información y metadatos del modelo.
- `requirements.txt`: dependencias de Python.

## Tecnologías

- Python
- TensorFlow / Keras
- Pandas
- Scikit-learn
- Joblib
- FastAPI / Uvicorn

## Ejecución de la API

Consulta el [README de la API](api/README.md) para las instrucciones de instalación y ejecución.