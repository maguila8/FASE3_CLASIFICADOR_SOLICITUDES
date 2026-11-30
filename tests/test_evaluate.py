
# Pruebas automatizadas para la evaluación

from sklearn.dummy import DummyClassifier

from src.evaluate import (
    evaluar_modelo,
    comparar_modelos
)


def test_evaluar_modelo():

    # Crear datos de prueba
    X_train = [
        "I need help with my order",
        "Where is my order",
        "I want a refund",
        "Please return my payment",
        "I cannot access my account",
        "My account is locked"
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

    # Entrenar un modelo sencillo para la prueba
    modelo = DummyClassifier(strategy="most_frequent")
    modelo.fit([[1], [2], [3], [4], [5], [6]], y_train)

    # Adaptar los datos de prueba al modelo
    X_test_numericos = [[1], [2], [3]]

    # Evaluar el modelo
    resultados, predicciones = evaluar_modelo(
        modelo,
        X_test_numericos,
        y_test,
        "Modelo_Prueba"
    )

    # Verificar que existan las métricas
    assert "Accuracy" in resultados
    assert "Precision_macro" in resultados
    assert "Recall_macro" in resultados
    assert "F1_macro" in resultados

    # Verificar que las métricas estén dentro del rango esperado
    assert 0 <= resultados["Accuracy"] <= 1
    assert 0 <= resultados["F1_macro"] <= 1

    # Verificar la cantidad de predicciones
    assert len(predicciones) == len(y_test)


def test_comparar_modelos():

    # Crear datos sencillos
    X_train = [[1], [2], [3], [4], [5], [6]]

    y_train = [
        "ORDER",
        "ORDER",
        "REFUND",
        "REFUND",
        "ACCOUNT",
        "ACCOUNT"
    ]

    X_test = [[1], [2], [3]]
    y_test = ["ORDER", "REFUND", "ACCOUNT"]

    modelo = DummyClassifier(strategy="most_frequent")
    modelo.fit(X_train, y_train)

    modelos = {
        "Modelo_Prueba": modelo
    }

    # Comparar modelos
    tabla, predicciones = comparar_modelos(
        modelos,
        X_test,
        y_test
    )

    # Verificar los resultados
    assert len(tabla) == 1
    assert "F1_macro" in tabla.columns
    assert "Modelo_Prueba" in predicciones


