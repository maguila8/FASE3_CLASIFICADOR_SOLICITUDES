
# Pruebas automatizadas para el entrenamiento

import pandas as pd

from src.train import (
    crear_modelo_base,
    entrenar_modelos
)


def test_entrenamiento_modelos():

    # Crear un conjunto pequeño de datos de ejemplo
    datos = pd.DataFrame({
        "instruction": [
            "I need help with my order",
            "Where is my order",
            "My order is delayed",
            "I want to track my order",
            "I have a problem with my order",

            "I want a refund",
            "Please return my payment",
            "I need my money back",
            "How can I request a refund",
            "I want to cancel and get a refund",

            "I cannot access my account",
            "I forgot my password",
            "Help me with my account",
            "My account is locked",
            "I need to update my account"
        ],
        "category": [
            "ORDER", "ORDER", "ORDER", "ORDER", "ORDER",
            "REFUND", "REFUND", "REFUND", "REFUND", "REFUND",
            "ACCOUNT", "ACCOUNT", "ACCOUNT", "ACCOUNT", "ACCOUNT"
        ]
    })

    X = datos["instruction"]
    y = datos["category"]

    # Comprobar el modelo base
    modelo_base = crear_modelo_base(X, y)

    predicciones_base = modelo_base.predict(X)

    assert len(predicciones_base) == len(y)

    # Entrenar los modelos principales
    modelos = entrenar_modelos(X, y)

    # Comprobar que se hayan entrenado ambos modelos
    assert "Regresion_Logistica" in modelos
    assert "Naive_Bayes" in modelos

    # Comprobar que los modelos puedan generar predicciones
    for modelo in modelos.values():

        predicciones = modelo.predict(X)

        assert len(predicciones) == len(y)

    print("Prueba de entrenamiento completada")
