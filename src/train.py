
# Funciones para entrenar y seleccionar los modelos de clasificación

import time

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.dummy import DummyClassifier


def crear_modelo_base(X_train, y_train):
    """
    Entrena un modelo base utilizando TF-IDF
    y la categoría más frecuente.
    """

    modelo_base = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clasificador", DummyClassifier(strategy="most_frequent"))
    ])

    modelo_base.fit(X_train, y_train)

    return modelo_base


def entrenar_modelos(X_train, y_train):
    """
    Entrena Regresión Logística y Naive Bayes
    utilizando TF-IDF y búsqueda de hiperparámetros.
    """

    # Configurar validación cruzada
    validacion = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Definir el pipeline de Regresión Logística
    pipeline_lr = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clasificador", LogisticRegression(max_iter=1000))
    ])

    # Definir los parámetros para Regresión Logística
    parametros_lr = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clasificador__C": [0.5, 1, 2]
    }

    # Buscar la mejor combinación de parámetros
    busqueda_lr = GridSearchCV(
        pipeline_lr,
        parametros_lr,
        cv=validacion,
        scoring="f1_macro",
        n_jobs=-1
    )

    # Entrenar y medir el tiempo
    inicio = time.time()
    busqueda_lr.fit(X_train, y_train)
    tiempo_lr = time.time() - inicio

    # Definir el pipeline de Naive Bayes
    pipeline_nb = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clasificador", MultinomialNB())
    ])

    # Definir los parámetros para Naive Bayes
    parametros_nb = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clasificador__alpha": [0.1, 0.5, 1.0]
    }

    # Buscar la mejor combinación de parámetros
    busqueda_nb = GridSearchCV(
        pipeline_nb,
        parametros_nb,
        cv=validacion,
        scoring="f1_macro",
        n_jobs=-1
    )

    # Entrenar y medir el tiempo
    inicio = time.time()
    busqueda_nb.fit(X_train, y_train)
    tiempo_nb = time.time() - inicio

    # Guardar los modelos entrenados
    modelos = {
        "Regresion_Logistica": busqueda_lr,
        "Naive_Bayes": busqueda_nb
    }

    # Mostrar resultados
    print("Entrenamiento finalizado")
    print("\nRegresión Logística:")
    print("Mejores parámetros:", busqueda_lr.best_params_)
    print("F1 de validación:", busqueda_lr.best_score_)
    print("Tiempo:", round(tiempo_lr, 2), "segundos")

    print("\nNaive Bayes:")
    print("Mejores parámetros:", busqueda_nb.best_params_)
    print("F1 de validación:", busqueda_nb.best_score_)
    print("Tiempo:", round(tiempo_nb, 2), "segundos")

    return modelos
