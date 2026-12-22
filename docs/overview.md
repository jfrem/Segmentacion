# Visión general y arranque

Servicio en Python (`>= 3.12`, validado en `3.14`) que extrae firmas y sellos sobre fondo transparente a partir de archivos `PDF`, `PNG`, `JPEG` o `TIFF`.

## Requisitos

- Python 3.14.
- ODBC Driver 18 for SQL Server (requerido solo para endpoints `/api/v1/erp/*`).
- Pesos en `models/`:
  - `models/doc_classifier_v1.pt`
  - `models/signature_v3_seg.pt`
  - `models/ink_separator_unet.pt`

## Arranque local

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" --no-deps
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.interfaces.api.app_factory:create_app --factory --port 8000
```

## Endpoints de consola y salud

- `GET /`: Consola web de desarrollo (con cabecera `Content-Security-Policy` estricta).
- `GET /health`: Sonda de vida (`{"status": "ok"}`).
- `GET /ready`: Verifica estado de los 3 modelos; si alguno no está cargado, intenta `warm_up()` en el pool de inferencia y retorna `200` (`ready`) o `503` (`not_ready`).

## Docker

```bash
docker build -t segmentacion .
docker run --rm -p 8000:8000 -e API_KEYS=cambia-esta-clave -v segmentacion-pred:/app/predictions segmentacion
```

La imagen ejecuta con usuario sin privilegios, `AUTH_ENABLED=true`, `EXPORT_DEBUG_IMAGE=false`, `YOLO_OFFLINE=true` y `YOLO_AUTOINSTALL=false`.
