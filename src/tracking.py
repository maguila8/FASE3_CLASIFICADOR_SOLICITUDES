
# Funciones para registrar y versionar modelos con MLflow

import mlflow
import mlflow.sklearn


def configurar_mlflow():
    """
    Configura el experimento de MLflow.
    """

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "Clasificacion_Mensajes_Atencion"
    )

    print("MLflow configurado correctamente")


def registrar_modelo(
    nombre_modelo,
    modelo,
    resultados,
    parametros
):
    """
    Registra parámetros, métricas y crea
    una versión del modelo en MLflow.
    """

    with mlflow.start_run(run_name=nombre_modelo):

        # Registrar parámetros
        mlflow.log_params(parametros)

        # Registrar métricas
        for metrica, valor in resultados.items():

            if isinstance(valor, (int, float)):
                mlflow.log_metric(metrica, valor)

        # Registrar y versionar el modelo
        mlflow.sklearn.log_model(
            sk_model=modelo,
            artifact_path="modelo",
            registered_model_name=nombre_modelo
        )

        print("Modelo registrado:", nombre_modelo)
        print("Versión guardada en Model Registry")


def registrar_monitoreo(
    metricas,
    drift,
    alertas,
    df_monitoreo
):
    """
    Registra las métricas y resultados del monitoreo en MLflow.
    """

    with mlflow.start_run(run_name="Monitoreo_Proactivo"):

        # Registrar métricas del monitoreo
        for nombre, valor in metricas.items():

            if isinstance(valor, (int, float)):
                mlflow.log_metric(nombre, valor)

        # Registrar resultados del análisis de drift
        for nombre, valor in drift.items():

            if isinstance(valor, (int, float)):
                mlflow.log_metric(nombre, valor)

        # Guardar el monitoreo como artefacto
        df_monitoreo.to_csv(
            "monitoreo_mlflow.csv",
            index=False
        )

        mlflow.log_artifact("monitoreo_mlflow.csv")

        # Registrar cantidad de alertas
        mlflow.log_metric(
            "cantidad_alertas",
            len(alertas)
        )

        print("Monitoreo registrado correctamente en MLflow.")
