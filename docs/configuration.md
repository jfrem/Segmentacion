# Configuración y variables de entorno

Toda la configuración se valida al arranque en `app/settings.py` (`Settings(BaseSettings)`) con `hide_input_in_errors=True` para evitar fugas de secretos en errores de validación. La plantilla de referencia está en `.env.example`.

## Seguridad y autenticación

| Variable | Por defecto | Regla |
| :--- | :--- | :--- |
| `AUTH_ENABLED` | `false` | Si es `true`, exige `API_KEYS` no vacío |
| `API_KEYS` | `[]` | Lista CSV; aceptada vía `X-API-Key`, `Authorization: Bearer` o `?api_key=` en WebSocket |
| `ID_HASH_SECRET` | `""` | Clave HMAC para nombres no-dispensa (`doc-<hash>`); vacía genera clave aleatoria por instancia |
| `CORS_ALLOWED_ORIGINS` | localhost/127.0.0.1 (`3000`, `8000`) | Rechaza `"*"` porque `allow_credentials=true` está activo |
| `LOG_LEVEL` | `INFO` | Valores válidos: `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG`, `NOTSET` |

## Modelos, almacenamiento y límites

| Grupo | Variables principales |
| :--- | :--- |
| Modelos | `SIGNATURE_MODEL_PATH`, `DOC_CLASSIFIER_MODEL_PATH`, `INK_SEPARATOR_MODEL_PATH`, `WARMUP_MODELS`, `MAX_CONCURRENT_INFERENCES` |
| Almacenamiento | `OUTPUT_DIR` (`predictions/pipeline`), `PREDICTIONS_TTL_SECONDS` (`3600`), `EXPORT_DEBUG_IMAGE` (`false`), `ANALYZE_ALLOWED_DIRS` |
| Límites | `MAX_UPLOAD_SIZE_BYTES` (`26214400`), `MAX_TOTAL_FILES` (`10`), `MAX_PDF_PAGES` (`10`), `PDF_DPI` (`200`), `PDF_MAX_DIMENSION` (`2800`), `SIGNATURE_MAX_EXPORT_DIMENSION` (`1600`) |

## Umbrales de decisión y en vivo

- Clasificador: `DOC_CLASSIFIER_IMAGE_SIZE` (`512`), `DOC_CLASSIFIER_MIN_CONFIDENCE` (`0.75`), `DOC_CLASSIFIER_ROTATION_RESCUE_CONFIDENCE` (`0.80`).
- Detección y decisión: `DETECTION_CONFIDENCE` (`0.15`), `SUPPORT_DETECTION_CONFIDENCE` (`0.10`), `DECISION_SCORE_THRESHOLD` (`0.60`), `DUPLICATE_IOU_THRESHOLD` (`0.50`), `DUPLICATE_CONTAINMENT_THRESHOLD` (`0.75`), `FORM_MIN_CONFIDENCE` (`0.60`), `FORM_MIN_CONTAINMENT` (`0.70`), `FORM_MARGIN_RATIO` (`0.03`), `FORM_LOWER_BAND` (`0.88`).
- Cámara en vivo: `WEBCAM_DETECTION_CONFIDENCE` (`0.45`), `LIVE_ACTA_CONFIDENCE` (`0.80`), `LIVE_FIRMA_CONFIDENCE` (`0.70`), `LIVE_MIN_QUALITY_SCORE` (`0.55`), `LIVE_STABILITY_WINDOW` (`5`), `LIVE_STABILITY_REQUIRED` (`3`), `LIVE_STABILITY_IOU_THRESHOLD` (`0.35`).

## Integración ERP

- SQL Server: `DB_SERVER`, `DB_DATABASE`, `DB_USER`, `DB_PASSWORD`, `DB_PORT` (`1433`), `DB_DRIVER`, `DB_ENCRYPT` (`"yes"` o `"no"`), `DB_TRUST_SERVER_CERTIFICATE` (`"yes"` o `"no"`), `DB_TIMEOUT` (`10`).
- SOAP: `ERP_SOAP_URL` (por defecto `https://mantisficc.discolmets.com.co:8439/FiccReportes/agetappdocumentos`).
