"""Preprocesado compartido entre el cuaderno de entrenamiento y la API."""
import pandas as pd

PDAYS_NO_CONTACT = 999      # Valor centinela: cliente sin contacto previo


def prepare_mlp_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Trata el valor centinela pdays=999 (cliente no contactado antes).

    - Crea 'contacted_before' (1 si el cliente fue contactado en una campaña anterior).
    - Sustituye 999 por 0 en 'pdays' para que no distorsione el escalado.
    """
    X = X.copy()                                    # Copia para no modificar el DataFrame original
    if "pdays" in X.columns:                        # Solo aplica si pdays está presente
        contacted = X["pdays"] != PDAYS_NO_CONTACT  # Booleano: True si fue contactado antes
        X["contacted_before"] = contacted.astype(int)  # Nueva variable binaria 0/1
        X["pdays"] = X["pdays"].where(contacted, 0)    # Sustituye 999 por 0 en pdays
    return X
