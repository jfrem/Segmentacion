FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Dependencias del sistema: OpenCV (libgl1, libglib2.0-0) y ODBC Driver 18 para SQL Server.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl gnupg ca-certificates unixodbc \
        libgl1 libglib2.0-0 \
    && . /etc/os-release \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft-2025.asc \
        | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64,arm64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/${VERSION_ID}/prod ${VERSION_CODENAME} main" \
        > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 \
    && apt-get purge -y --auto-remove curl gnupg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch y torchvision desde el indice CPU, antes del lock (que los fija con las mismas versiones).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

# Versiones exactas del entorno validado (generado con pip freeze).
COPY requirements.lock ./
RUN pip install -r requirements.lock

COPY app ./app
COPY models ./models

# Usuario sin privilegios; predictions/ es el volumen de salida.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/predictions \
    && chown -R appuser:appuser /app/predictions
USER appuser

# YOLO_OFFLINE/YOLO_AUTOINSTALL: Ultralytics no envia telemetria ni instala paquetes solo.
# Deben estar en el entorno del proceso antes de importar ultralytics.
ENV AUTH_ENABLED=true \
    EXPORT_DEBUG_IMAGE=false \
    OUTPUT_DIR=predictions/pipeline \
    YOLO_OFFLINE=true \
    YOLO_AUTOINSTALL=false

VOLUME ["/app/predictions"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# AUTH_ENABLED=true exige API_KEYS: pasarlo en tiempo de ejecucion (-e API_KEYS=...), nunca en la imagen.
CMD ["uvicorn", "app.interfaces.api.app_factory:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
