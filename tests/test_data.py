
# Pruebas automatizadas para la limpieza de datos

import pandas as pd

from src.data import limpiar_datos


def test_limpiar_datos():

    # Crear datos de ejemplo
    datos = pd.DataFrame({
        "instruction": [
            "  Necesito ayuda con mi pedido  ",
            "Quiero solicitar un reembolso",
            "",
            None
        ],
        "category": [
            "ORDER",
            "REFUND",
            "ACCOUNT",
            "ACCOUNT"
        ],
        "response": [
            "Respuesta 1",
            "Respuesta 2",
            "Respuesta 3",
            "Respuesta 4"
        ]
    })

    # Ejecutar la función de limpieza
    datos_limpios = limpiar_datos(datos)

    # Verificar que solo existan las columnas necesarias
    assert list(datos_limpios.columns) == [
        "instruction",
        "category"
    ]

    # Verificar que se eliminaron los registros vacíos
    assert len(datos_limpios) == 2

    # Verificar que se eliminaron los espacios
    assert datos_limpios.iloc[0]["instruction"] == (
        "Necesito ayuda con mi pedido"
    )

    # Verificar que no existan mensajes vacíos
    assert (datos_limpios["instruction"] != "").all()

    # Verificar que los datos originales no se modificaron
    assert "response" in datos.columns

    print("Prueba de limpieza completada")
