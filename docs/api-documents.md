# API de Documentos y Artefactos

Todas las rutas bajo `/api/v1/` requieren `X-API-Key` o `Authorization: Bearer` cuando `AUTH_ENABLED=true`; las solicitudes CORS `OPTIONS` son la excepción de preflight. Cada respuesta HTTP incluye `X-Correlation-ID`.

## Endpoints

### `POST /api/v1/documents/upload`
Recibe `multipart/form-data` con uno o varios archivos (`files`, hasta `MAX_TOTAL_FILES`) en formato `PDF`, `PNG`, `JPEG` o `TIFF`.

Parámetros query opcionales:
- `document_mode`: `strict_acta` (por defecto) o `generic`.
- `inline_base64`: `false` (por defecto) o `true` para incluir `image_base64` y `mask_base64` en la respuesta.

### `POST /api/v1/documents/analyze`
Analiza un PDF, PNG, JPEG o TIFF local dentro de `ANALYZE_ALLOWED_DIRS`:

```json
{
  "pdf_path": "ruta/al/archivo.pdf",
  "page_index": 0,
  "document_mode": "strict_acta",
  "inline_base64": false
}
```

### `GET /api/v1/documents/drive/{file_id}`
Descarga un PDF público desde Google Drive respetando `MAX_UPLOAD_SIZE_BYTES` y validando cabecera `%PDF-`.

El identificador debe tener entre 10 y 128 caracteres (`[A-Za-z0-9_-]`). El cliente reintenta
respuestas de cuota de Drive hasta tres veces y devuelve el PDF como `application/pdf`.

### `GET /api/v1/artifacts/{document_id}/{run_id}/{filename}`
Sirve los PNG generados (`mask_url`, `segmented_image_url`) o el JPG de depuración (`debug_image_url`) con `Cache-Control: no-store`.
`metadata.json` se escribe para auditoría, pero no se sirve por esta ruta. El almacén valida
los segmentos de ruta y solo permite archivos generados por él.

### OpenAPI

- `GET /api/v1/openapi.json`: especificación OpenAPI de FastAPI.
- `GET /api/v1/docs`: Swagger UI. Redoc está desactivado.

## Campos clave de `AnalysisResponse`

- `status`: `SIGNATURE_FOUND`, `EXTRACTION_REJECTED`, `UNCERTAIN`, `LOW_QUALITY_DOCUMENT`, `NO_SIGNATURE`, `DOCUMENT_REJECTED`, `PROCESSING_ERROR`.
- `bbox` (`{x, y, width, height}` en píxeles) y `bbox_normalized` (`[left, top, right, bottom]` en `0..1`).
- `signature_color`: mediana `[R, G, B]` de la tinta extraída.
- `extracted_signatures`: lista de firmas/sellos aceptados con `png_validation`, `is_primary`, `bbox_normalized`, `signature_color` y opcionalmente `image_base64` / `mask_base64`.
- `pages_summary`: resumen por página analizada.
- `document_mode`: modo solicitado (`strict_acta` o `generic`); en `generic` se omite la
  clasificación de acta y se extraen firmas/sellos detectados.
- `processing_time_ms`, `page_index`, `total_pages` y `pages_analyzed`: trazabilidad del
  procesamiento multipágina. `page_index` es cero-based.
