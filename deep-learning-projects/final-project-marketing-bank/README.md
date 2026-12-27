# Bank Marketing Prediction – Deep Learning

🇪🇸 [Leer en español](README_ES.md)

## Overview

Final project based on the [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) dataset (telemarketing campaigns of a Portuguese bank, 2008–2010).

The goal is to predict, **before the call is made**, whether a customer will subscribe to a term deposit. The variable `duration` is therefore excluded to avoid data leakage, class imbalance (~11 % positives) is handled with class weights and a decision threshold tuned on validation, and a Random Forest and an MLP neural network are compared.

The deployed model is an MLP with **7 input variables** (ROC-AUC ≈ 0.816 and F1 ≈ 0.50 on the test set), served through a REST API.

## Project Structure

- **notebook/**: Jupyter Notebook containing the project development, data analysis, model training, and evaluation.
- **api/**: API implementation for serving predictions using the trained neural network.

## API Components

- `app.py`: API application (FastAPI).
- `preprocessing.py`: Data preprocessing functionality.
- `models/bank_marketing_mlp.keras`: Trained neural network model.
- `models/bank_marketing_preprocessor.joblib`: Saved data preprocessor.
- `models/model_card.json`: Model information and metadata.
- `requirements.txt`: Python dependencies.

## Technologies

- Python
- TensorFlow / Keras
- Pandas
- Scikit-learn
- Joblib
- FastAPI / Uvicorn

## Running the API

See the [API README](api/README.md) for installation and execution instructions.