
# Imagen base de Python
FROM python:3.12-slim

# Directorio de trabajo
WORKDIR /app

# Instalar dependencias de la API
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copiar la API y el modelo entrenado
COPY app/ ./app/
COPY modelo/ ./modelo/

# Puerto de la API
EXPOSE 8000

# Iniciar FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
