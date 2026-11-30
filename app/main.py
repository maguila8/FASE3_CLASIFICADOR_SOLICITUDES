
# Importar las librerías necesarias
from pathlib import Path
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# Obtener la ubicación del proyecto
RUTA_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_MODELO = RUTA_PROYECTO / "modelo" / "modelo_regresion_logistica.joblib"


# Cargar el modelo de Fase 3
modelo = joblib.load(RUTA_MODELO)


# Crear la aplicación
app = FastAPI(
    title="Clasificador de Solicitudes",
    description="API para clasificar mensajes utilizando el modelo de Fase 3",
    version="2.0.0"
)


# Definir los datos que recibirá la API
class Mensaje(BaseModel):
    asunto: str = ""
    cuerpo: str


# Endpoint para comprobar que la API funciona
@app.get("/")
def inicio():
    return {
        "mensaje": "API de clasificación funcionando correctamente",
        "modelo": "Regresión Logística - Fase 3"
    }


# Endpoint para clasificar mensajes
@app.post("/predecir")
def predecir(mensaje: Mensaje):

    # Unir el asunto y el cuerpo del mensaje
    texto = f"{mensaje.asunto} {mensaje.cuerpo}".strip()

    # Validar que exista texto
    if not texto:
        raise HTTPException(
            status_code=400,
            detail="El mensaje no puede estar vacío"
        )

    # Realizar la predicción
    categoria = modelo.predict([texto])[0]

    # Obtener la probabilidad más alta
    probabilidades = modelo.predict_proba([texto])[0]
    probabilidad = float(max(probabilidades))

    # Identificar solicitudes que requieren revisión manual
    requiere_revision = probabilidad < 0.70

    # Devolver el resultado
    return {
        "categoria_predicha": str(categoria),
        "probabilidad": round(probabilidad, 4),
        "requiere_revision": requiere_revision
    }

