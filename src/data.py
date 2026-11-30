
# Funciones para cargar y limpiar los datos

from datasets import load_dataset
import pandas as pd
import os


def cargar_dataset_bitext():
    """
    Descarga y carga el dataset público de Bitext.
    """

    dataset = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    )

    df = dataset["train"].to_pandas()

    return df


def limpiar_datos(datos):
    """
    Limpia los mensajes y conserva las columnas
    necesarias para la clasificación.
    """

    # Crear una copia para conservar los datos originales
    datos_limpios = datos.copy()

    # Conservar las columnas utilizadas por el modelo
    datos_limpios = datos_limpios[["instruction", "category"]]

    # Eliminar espacios al inicio y al final
    datos_limpios["instruction"] = (
        datos_limpios["instruction"].str.strip()
    )

    # Eliminar registros sin mensaje o categoría
    datos_limpios = datos_limpios.dropna(
        subset=["instruction", "category"]
    )

    # Eliminar mensajes vacíos
    datos_limpios = datos_limpios[
        datos_limpios["instruction"] != ""
    ]

    # Reiniciar índices
    datos_limpios = datos_limpios.reset_index(drop=True)

    return datos_limpios


def guardar_datos(datos, ruta):
    """
    Guarda los datos en formato CSV.
    """

    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    datos.to_csv(
        ruta,
        index=False,
        encoding="utf-8"
    )

    print("Archivo guardado:", ruta)
