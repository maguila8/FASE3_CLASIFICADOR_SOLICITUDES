
# Funciones para monitorear el modelo de clasificación

import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def monitorear_modelo(
    modelo,
    X_test,
    y_test,
    umbral_confianza=0.70,
    limite=500
):
    """
    Monitorea las predicciones del modelo y registra
    tiempo de respuesta, confianza y revisión manual.
    """

    registros = []

    # Seleccionar la cantidad de mensajes a monitorear
    mensajes = list(X_test)[:limite]
    categorias_reales = list(y_test)[:limite]

    # Procesar cada mensaje
    for mensaje, categoria_real in zip(
        mensajes,
        categorias_reales
    ):

        inicio = time.perf_counter()

        try:
            # Obtener la categoría predicha
            prediccion = modelo.predict([mensaje])[0]

            # Obtener la confianza de la predicción
            probabilidades = modelo.predict_proba([mensaje])[0]
            confianza = float(np.max(probabilidades))

            error = False

        except Exception:
            prediccion = None
            confianza = 0.0
            error = True

        # Medir tiempo de respuesta
        tiempo_respuesta = (
            time.perf_counter() - inicio
        ) * 1000

        # Determinar si necesita revisión manual
        revision_manual = (
            error or confianza < umbral_confianza
        )

        registros.append({
            "mensaje": mensaje,
            "categoria_real": categoria_real,
            "categoria_predicha": prediccion,
            "confianza": confianza,
            "tiempo_respuesta_ms": tiempo_respuesta,
            "revision_manual": revision_manual,
            "error": error
        })

    # Crear tabla de monitoreo
    df_monitoreo = pd.DataFrame(registros)

    # Separar predicciones exitosas
    df_validos = df_monitoreo[
        df_monitoreo["error"] == False
    ]

    # Calcular métricas de monitoreo
    total = len(df_monitoreo)

    if total > 0:

        latencia_p95 = np.percentile(
            df_monitoreo["tiempo_respuesta_ms"],
            95
        )

        tasa_errores = (
            df_monitoreo["error"].mean() * 100
        )

        solicitudes_revision = int(
            df_monitoreo["revision_manual"].sum()
        )

    else:
        latencia_p95 = 0
        tasa_errores = 0
        solicitudes_revision = 0

    if len(df_validos) > 0:

        confianza_promedio = (
            df_validos["confianza"].mean() * 100
        )

        accuracy = accuracy_score(
            df_validos["categoria_real"],
            df_validos["categoria_predicha"]
        )

        precision = precision_score(
            df_validos["categoria_real"],
            df_validos["categoria_predicha"],
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            df_validos["categoria_real"],
            df_validos["categoria_predicha"],
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            df_validos["categoria_real"],
            df_validos["categoria_predicha"],
            average="macro",
            zero_division=0
        )

    else:
        confianza_promedio = 0
        accuracy = 0
        precision = 0
        recall = 0
        f1 = 0

    metricas = {
        "total_solicitudes": total,
        "latencia_p95_ms": float(latencia_p95),
        "tasa_errores_pct": float(tasa_errores),
        "confianza_promedio_pct": float(confianza_promedio),
        "solicitudes_revision": solicitudes_revision,
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1)
    }

    return df_monitoreo, metricas


def calcular_drift(datos_referencia, datos_actuales):
    """
    Calcula una señal básica de data drift
    comparando la longitud promedio de los mensajes.
    """

    longitud_referencia = (
        datos_referencia.astype(str)
        .str.split()
        .str.len()
        .mean()
    )

    longitud_actual = (
        datos_actuales.astype(str)
        .str.split()
        .str.len()
        .mean()
    )

    if longitud_referencia > 0:

        diferencia = abs(
            longitud_actual - longitud_referencia
        ) / longitud_referencia * 100

    else:
        diferencia = 0 if longitud_actual == 0 else 100

    return {
        "longitud_promedio_referencia": float(
            longitud_referencia
        ),
        "longitud_promedio_actual": float(
            longitud_actual
        ),
        "drift_pct": float(diferencia)
    }


def generar_alertas(
    metricas,
    drift_pct,
    latencia_max=500,
    errores_max=1,
    confianza_min=70,
    drift_max=20
):
    """
    Genera alertas cuando se incumplen los indicadores SLO.
    """

    alertas = []

    if metricas["latencia_p95_ms"] > latencia_max:
        alertas.append("Aumento de latencia")

    if metricas["tasa_errores_pct"] > errores_max:
        alertas.append("Tasa de errores elevada")

    if metricas["confianza_promedio_pct"] < confianza_min:
        alertas.append("Pérdida de confianza")

    if drift_pct > drift_max:
        alertas.append("Cambio en la distribución de datos")

    if not alertas:
        alertas.append("Sin alertas: indicadores dentro de los límites")

    return alertas
