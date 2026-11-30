
# Archivo principal del proyecto
# Flujo de clasificación de solicitudes

from sklearn.model_selection import train_test_split

from src.data import (
    cargar_dataset_bitext,
    limpiar_datos,
    guardar_datos
)

from src.train import (
    crear_modelo_base,
    entrenar_modelos
)

from src.evaluate import comparar_modelos

from src.tracking import (
    configurar_mlflow,
    registrar_modelo
)


def main():

    print("Iniciando proyecto de clasificación...")

    # 1. Cargar datos
    datos = cargar_dataset_bitext()

    print("Datos originales:", datos.shape)

    # 2. Limpiar datos
    datos_limpios = limpiar_datos(datos)

    print("Datos después de limpieza:", datos_limpios.shape)

    # 3. Guardar datos limpios
    guardar_datos(
        datos_limpios,
        "datos/datos_limp/bitext_limpio.csv"
    )

    # 4. Separar variables
    X = datos_limpios["instruction"]
    y = datos_limpios["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    # 5. Entrenar modelo base
    modelo_base = crear_modelo_base(X_train, y_train)

    # 6. Entrenar modelos principales
    modelos = entrenar_modelos(X_train, y_train)

    # 7. Evaluar y comparar modelos
    resultados, predicciones = comparar_modelos(
        modelos,
        X_test,
        y_test
    )

    # 8. Configurar MLflow
    configurar_mlflow()

    # 9. Registrar modelos y resultados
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

    print("\nProceso finalizado correctamente.")


if __name__ == "__main__":
    main()
