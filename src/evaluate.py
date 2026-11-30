
# Funciones para evaluar los modelos de clasificación

import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluar_modelo(modelo, X_test, y_test, nombre_modelo):
    """
    Evalúa un modelo utilizando el conjunto de prueba.
    """

    # Medir el tiempo de predicción
    inicio = time.time()
    predicciones = modelo.predict(X_test)
    tiempo_respuesta = time.time() - inicio

    # Calcular métricas de clasificación
    accuracy = accuracy_score(y_test, predicciones)

    precision = precision_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    # Organizar resultados
    resultados = {
        "Modelo": nombre_modelo,
        "Accuracy": accuracy,
        "Precision_macro": precision,
        "Recall_macro": recall,
        "F1_macro": f1,
        "Tiempo_prediccion_segundos": tiempo_respuesta
    }

    print("\nResultados de", nombre_modelo)
    print(classification_report(
        y_test,
        predicciones,
        zero_division=0
    ))

    return resultados, predicciones


def comparar_modelos(modelos, X_test, y_test):
    """
    Evalúa los modelos entrenados y genera
    una tabla comparativa.
    """

    resultados = {}
    predicciones_modelos = {}

    for nombre, modelo in modelos.items():

        resultado, predicciones = evaluar_modelo(
            modelo,
            X_test,
            y_test,
            nombre
        )

        resultados[nombre] = resultado
        predicciones_modelos[nombre] = predicciones

    # Crear tabla comparativa
    tabla_resultados = pd.DataFrame(
        resultados.values()
    )

    print("\nComparación de modelos:")
    print(tabla_resultados)

    return tabla_resultados, predicciones_modelos
