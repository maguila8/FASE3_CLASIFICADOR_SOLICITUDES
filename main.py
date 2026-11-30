
import os
import joblib

from sklearn.model_selection import train_test_split

from src.data import (
    cargar_dataset_bitext,
    limpiar_datos,
    guardar_datos
)

from src.train import crear_modelo_base, entrenar_modelos
from src.evaluate import comparar_modelos

from src.tracking import (
    configurar_mlflow,
    registrar_modelo,
    registrar_monitoreo
)

from src.monitoring import (
    monitorear_modelo,
    calcular_drift,
    generar_alertas
)


def main():

    print("Iniciando proyecto de clasificación...")

    # 1. Cargar y limpiar datos
    datos = cargar_dataset_bitext()

    print("Datos originales:", datos.shape)

    datos_limpios = limpiar_datos(datos)

    print("Datos después de limpieza:", datos_limpios.shape)

    guardar_datos(
        datos_limpios,
        "datos/datos_limp/bitext_limpio.csv"
    )

    # 2. Separar datos de entrenamiento y prueba
    X = datos_limpios["instruction"]
    y = datos_limpios["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 3. Entrenar modelos
    modelo_base = crear_modelo_base(X_train, y_train)

    modelos = entrenar_modelos(X_train, y_train)

    # 4. Evaluar y comparar modelos
    resultados, predicciones = comparar_modelos(
        modelos,
        X_test,
        y_test
    )

    print("\nResultados de evaluación:")
    print(resultados)

    # 5. Monitorear el modelo seleccionado
    modelo_seleccionado = modelos[
        "Regresion_Logistica"
    ].best_estimator_

    # Exportar el modelo para utilizarlo en FastAPI
    os.makedirs("modelo", exist_ok=True)

    joblib.dump(
        modelo_seleccionado,
        "modelo/modelo_regresion_logistica.joblib"
    )

    print("Modelo exportado correctamente para la API.")

    df_monitoreo, metricas_monitoreo = monitorear_modelo(
        modelo_seleccionado,
        X_test,
        y_test,
        umbral_confianza=0.70,
        limite=500
    )

    # 6. Calcular cambio en la distribución de datos
    drift = calcular_drift(X_train, X_test)

    # 7. Generar alertas
    alertas = generar_alertas(
        metricas_monitoreo,
        drift["drift_pct"]
    )

    print("\nMétricas de monitoreo:")
    print(metricas_monitoreo)

    print("\nResultado del análisis de drift:")
    print(drift)

    print("\nAlertas:")
    for alerta in alertas:
        print("-", alerta)

    # 8. Guardar resultados del monitoreo
    os.makedirs("resultados", exist_ok=True)

    df_monitoreo.to_csv(
        "resultados/monitoreo.csv",
        index=False,
        encoding="utf-8"
    )

    print("\nArchivo de monitoreo guardado correctamente.")

    # 9. Configurar MLflow y registrar modelos
    configurar_mlflow()

    for nombre, modelo in modelos.items():

        metricas = resultados[
            resultados["Modelo"] == nombre
        ].iloc[0].to_dict()

        parametros = modelo.best_params_

        registrar_modelo(
            nombre,
            modelo.best_estimator_,
            metricas,
            parametros
        )

    # 10. Registrar resultados del monitoreo en MLflow
    registrar_monitoreo(
        metricas_monitoreo,
        drift,
        alertas,
        df_monitoreo
    )

    print("\nProceso finalizado correctamente.")


if __name__ == "__main__":
    main()
