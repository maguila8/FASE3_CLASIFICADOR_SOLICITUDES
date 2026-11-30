
# Pruebas automatizadas para el monitoreo del modelo

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier

from src.monitoring import (
    monitorear_modelo,
    calcular_drift,
    generar_alertas
)


def test_monitorear_modelo():

    # Crear datos de ejemplo
    X_train = [
        "I need help with my order",
        "Where is my order",
        "I want a refund",
        "Please return my payment",
        "My account is locked",
        "I need account assistance"
    ]

    y_train = [
        "ORDER",
        "ORDER",
        "REFUND",
        "REFUND",
        "ACCOUNT",
        "ACCOUNT"
    ]

    X_test = [
        "I need help with my order",
        "I want a refund",
        "My account is locked"
    ]

    y_test = [
        "ORDER",
        "REFUND",
        "ACCOUNT"
    ]

    # Crear y entrenar un modelo sencillo
    modelo = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clasificador", DummyClassifier(
            strategy="most_frequent"
        ))
    ])

    modelo.fit(X_train, y_train)

    # Ejecutar monitoreo
    df_monitoreo, metricas = monitorear_modelo(
        modelo,
        X_test,
        y_test
    )

    # Comprobar registros
    assert len(df_monitoreo) == 3

    # Comprobar columnas
    assert "confianza" in df_monitoreo.columns
    assert "tiempo_respuesta_ms" in df_monitoreo.columns
    assert "revision_manual" in df_monitoreo.columns
    assert "error" in df_monitoreo.columns

    # Comprobar métricas
    assert metricas["total_solicitudes"] == 3
    assert 0 <= metricas["accuracy"] <= 1
    assert metricas["latencia_p95_ms"] >= 0


def test_calcular_drift():

    # Crear mensajes de referencia y actuales
    referencia = pd.Series([
        "I need help",
        "Where is my order"
    ])

    actuales = pd.Series([
        "I need help with my order today",
        "Where is my order please"
    ])

    resultado = calcular_drift(
        referencia,
        actuales
    )

    assert "drift_pct" in resultado
    assert resultado["drift_pct"] > 0


def test_generar_alertas():

    # Simular métricas que incumplen los SLO
    metricas = {
        "latencia_p95_ms": 650,
        "tasa_errores_pct": 2,
        "confianza_promedio_pct": 45
    }

    alertas = generar_alertas(
        metricas,
        drift_pct=30
    )

    # Comprobar que se detecten las alertas
    assert "Aumento de latencia" in alertas
    assert "Tasa de errores elevada" in alertas
    assert "Pérdida de confianza" in alertas
    assert "Cambio en la distribución de datos" in alertas


def test_generar_alertas_sin_incidentes():

    # Simular métricas dentro de los límites
    metricas = {
        "latencia_p95_ms": 100,
        "tasa_errores_pct": 0,
        "confianza_promedio_pct": 95
    }

    alertas = generar_alertas(
        metricas,
        drift_pct=5
    )

    assert alertas == [
        "Sin alertas: indicadores dentro de los límites"
    ]
