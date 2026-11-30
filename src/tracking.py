
# Funciones para registrar experimentos con MLflow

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
    Registra parámetros, métricas y modelo en MLflow.
    """

    with mlflow.start_run(run_name=nombre_modelo):

        # Registrar parámetros
        mlflow.log_params(parametros)

        # Registrar métricas
        for metrica, valor in resultados.items():

            if isinstance(valor, (int, float)):
                mlflow.log_metric(metrica, valor)

        # Registrar modelo
        mlflow.sklearn.log_model(
            modelo,
            artifact_path="modelo"
        )

        print("Modelo registrado:", nombre_modelo)
