# Segmentacion

Servicio que extrae la firma (y el sello) de actas de entrega de dispensacion en PDF. Clasifica
la pagina, detecta firmas y sellos con YOLO, aisla los trazos sobre fondo transparente y expone
el resultado por una API FastAPI, una consola web de desarrollo y una integracion con el ERP
(SQL Server, SOAP y Google Drive).

La documentación completa del proyecto sigue el patrón `llms.txt` en [docs/llms.txt](docs/llms.txt) con guías modulares en `docs/`.

## Requisitos

- Python 3.14 (el codigo exige `>=3.12`).
- ODBC Driver 18 para SQL Server (solo si se usan los endpoints ERP).
- Pesos en `models/`: `signature_v3_seg.pt`, `doc_classifier_v1.pt`, `ink_separator_unet.pt`.

## Arranque local

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" --no-deps
Copy-Item .env.example .env   # y completa los valores necesarios
.\.venv\Scripts\python.exe -m uvicorn app.interfaces.api.app_factory:create_app --factory --port 8000
```

Abre `http://localhost:8000/` para la consola. `GET /health` indica que el proceso vive y
`GET /ready` inspecciona los tres modelos y, si alguno no esta cargado, intenta calentarlos en el
pool de inferencia. Responde 200 solo si los tres quedan `loaded`; en otro caso responde 503.

`requirements.lock` fija las versiones exactas del entorno validado. En Linux, `torch` y
`torchvision` se instalan antes desde el indice CPU de PyTorch (ver `Dockerfile`).

## Docker

```bash
docker build -t segmentacion .
docker run --rm -p 8000:8000 -e API_KEYS=cambia-esta-clave -v segmentacion-pred:/app/predictions segmentacion
```

La imagen corre con un usuario sin privilegios, `AUTH_ENABLED=true` y
`EXPORT_DEBUG_IMAGE=false`. Con `AUTH_ENABLED=true` la app no arranca sin `API_KEYS`. Pasa las
credenciales del ERP con `-e DB_*` o `--env-file`; nunca las incluyas en la imagen.

## Variables de entorno

Todas estan en [.env.example](.env.example); el nombre es el del campo en mayusculas. Las listas
se escriben separadas por comas y las rutas relativas parten de la raiz del proyecto.

| Grupo | Variables principales |
| :-- | :-- |
| Seguridad | `AUTH_ENABLED` (por defecto `false`), `API_KEYS`, `CORS_ALLOWED_ORIGINS`, `ID_HASH_SECRET` (fijalo para que los ids `doc-<hash>` sean estables entre reinicios y workers) |
| Modelos | `SIGNATURE_MODEL_PATH`, `DOC_CLASSIFIER_MODEL_PATH`, `INK_SEPARATOR_MODEL_PATH`, `WARMUP_MODELS`, `MAX_CONCURRENT_INFERENCES` |
| Salidas | `OUTPUT_DIR`, `PREDICTIONS_TTL_SECONDS` (3600), `EXPORT_DEBUG_IMAGE` (`false`), `ANALYZE_ALLOWED_DIRS` |
| Limites | `MAX_UPLOAD_SIZE_BYTES`, `MAX_TOTAL_FILES`, `MAX_PDF_PAGES`, `PDF_DPI`, `PDF_MAX_DIMENSION` |
| Umbrales | `DETECTION_CONFIDENCE`, `DECISION_SCORE_THRESHOLD`, `FORM_*`, `LIVE_*`, `DOC_CLASSIFIER_*` |
| ERP | `DB_SERVER`, `DB_DATABASE`, `DB_USER`, `DB_PASSWORD`, `DB_PORT`, `DB_DRIVER`, `DB_ENCRYPT`, `DB_TRUST_SERVER_CERTIFICATE`, `DB_TIMEOUT`, `ERP_SOAP_URL` |

Si faltan las credenciales `DB_*`, la app arranca y los endpoints ERP responden 503.

> **Telemetria de Ultralytics.** Por defecto Ultralytics envia eventos de uso (identificador de
> instalacion, versiones, nombre del modelo, tiempos; no imagenes ni textos) y puede instalar
> paquetes por su cuenta. Define `YOLO_OFFLINE=true` y `YOLO_AUTOINSTALL=false` **en el entorno
> del proceso, antes de arrancarlo** (la imagen Docker ya lo hace). Poner estas variables solo en
> `.env` no basta en local: la app no las carga en `os.environ` antes de importar Ultralytics;
> exportalas en el shell (`$env:YOLO_OFFLINE="true"` en PowerShell) o usa `docker run --env-file`.

> **`OUTPUT_DIR`.** Debe ser una subcarpeta (por defecto `predictions/pipeline`). El almacen
> rechaza la raiz del proyecto, sus ancestros y la raiz del disco, y la limpieza por TTL solo
> borra los archivos que el propio almacen genera en `<documento>/<ejecucion>/`.

> La imagen de depuracion (`EXPORT_DEBUG_IMAGE=true`) muestra el acta completa con datos del
> paciente. Mantenla desactivada fuera de pruebas.

## Endpoints

Todo lo de `/api/v1/` exige API key (`X-API-Key` o `Authorization: Bearer`) cuando
`AUTH_ENABLED=true` (las solicitudes CORS `OPTIONS` son preflight y no se autentican). Son
publicas `/`, `/health`, `/ready`, `/llms.txt`, `/docs/*.md`, `/static/*`; el WebSocket
`/ws/detect` siempre se autentica cuando `AUTH_ENABLED=true`.

| Metodo y ruta | Uso |
| :-- | :-- |
| `POST /api/v1/documents/upload` | Sube hasta `MAX_TOTAL_FILES` PDFs, PNG, JPEG o TIFF y devuelve un resultado por archivo |
| `POST /api/v1/documents/analyze` | Analiza un PDF, PNG, JPEG o TIFF local dentro de los directorios permitidos (`pdf_path`, `page_index` opcional) |
| `GET /api/v1/documents/drive/{file_id}` | Descarga un PDF publico de Google Drive |
| `GET /api/v1/artifacts/...` | Sirve PNG de firma/mascara o JPG de depuracion; solo acepta artefactos generados y responde `Cache-Control: no-store` |
| `GET /api/v1/erp/dispensaciones/{dis_det_nro}/completa` | Adjuntos y facturas con la URL SOAP del documento |
| `GET /api/v1/erp/...` (adjuntos y facturas) | Consultas ERP por separado |
| `PUT /api/v1/erp/dispensaciones/firma` | Guarda la firma en el ERP (escribe en SQL Server) |
| `WS /ws/detect` | Deteccion en vivo desde la camara |
| `GET /llms.txt`, `GET /docs/llms.txt`, `GET /docs/{page}.md` | Indice y paginas Markdown publicas de esta documentacion |

Cada respuesta incluye `X-Correlation-ID` (se acepta uno propio de 8 a 64 caracteres
`[A-Za-z0-9_-]`).

## Estados

| Estado | Significado |
| :-- | :-- |
| `SIGNATURE_FOUND` | Hay al menos un PNG de firma valido |
| `EXTRACTION_REJECTED` | Se detecto firma o sello, pero el PNG no paso la validacion o quedo fuera del area de firma |
| `UNCERTAIN` | Solo hay manuscritos sin confirmar como firma |
| `LOW_QUALITY_DOCUMENT` | La pagina tiene calidad insuficiente |
| `NO_SIGNATURE` | Documento valido sin firma |
| `DOCUMENT_REJECTED` | No es un acta autorizada |
| `PROCESSING_ERROR` | Error inesperado (mensaje generico, detalle solo en logs) |

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q --cov=app/domain --cov=app/application --cov-fail-under=85
.\.venv\Scripts\python.exe -m ruff check .
```

Las pruebas no usan red, SQL Server, `.env` ni PDFs reales.

## Benchmark

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_golden_set.py --input-dir <carpeta> `
    [--manifest manifiesto.csv] [--baseline batch_summary.json] [--output predictions/benchmark.json] [--limit N]
```

El manifiesto es un CSV `document_id,expected_status,expected_signatures`. El informe da la
distribucion de estados, los aciertos contra el manifiesto, las diferencias contra la linea
base, el total de `out_of_form_region` y las latencias P50 y P95. Sale con codigo 1 si falla
alguna expectativa. Los PDFs reales contienen datos de pacientes: borra `predictions/` al
terminar.
