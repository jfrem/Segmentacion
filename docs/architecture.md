# Arquitectura hexagonal y capas

El código fuente bajo `app/` respeta una dirección de dependencias estricta:

```text
interfaces  ──▶  application  ──▶  domain
     │              ▲              ▲
     └──────────▶ infrastructure ──┘
                    │
                    └── implements application.ports
```

## Responsabilidad por capa

- **`app/domain/`**: Reglas de negocio puras, enumeraciones cerradas (`enums.py`), modelos inmutables (`models.py`), jerarquía `AppError` (`errors.py`), geometría (`geometry.py`), política de decisión (`decision_policy.py`), validación PNG (`png_policy.py`), calidad (`quality_policy.py`) y estabilidad en vivo (`live_policy.py`).
- **`app/application/`**: Puertos congelados (`ports.py`), orquestación por documento (`process_document.py`), casos de uso ERP (`erp_use_cases.py`), sesión en vivo (`live_use_case.py`), concurrencia acotada (`concurrency.py`) e identificadores anonimizados (`identifiers.py`).
- **`app/infrastructure/`**: Adaptadores concretos para PyMuPDF/OpenCV (`pdf/`), modelos YOLO/U-Net (`ml/`), limpieza de máscaras y orientación (`vision/`), almacén con TTL (`storage/`), logging JSON con redacción de PII (`logging.py`) y clientes SQL Server/SOAP/Drive (`erp/`).
- **`app/interfaces/`**:
  - `container.py`: único módulo (*composition root*) que instancia adaptadores de infraestructura y construye `Container`.
  - `api/`: fábrica FastAPI (`app_factory.py`), middlewares ASGI (`middleware.py`), esquemas Pydantic (`schemas.py`) y routers (`documents.py`, `erp.py`, `artifacts.py`, `live.py`, `system.py`).
  - `static/`: consola web (`index.html`, `dev-ui.js`, `dev-ui.css`) sin `innerHTML` ni scripts inline.

`app/interfaces/container.py` es el composition root: importa y conecta infraestructura concreta
con los puertos de `application`. La infraestructura puede importar `application.ports` y
`domain`, pero `domain` no importa infraestructura, interfaces, FastAPI, torch, PyMuPDF ni E/S.

## Respuestas de error (`ErrorCode`)

Las respuestas de error HTTP gestionadas por la aplicación devuelven
`{"detail": ..., "message_code": "<ErrorCode>"}` con alguno de los valores de `ErrorCode`:

`INVALID_INPUT`, `INVALID_FILE_TYPE`, `INVALID_DOCUMENT`, `VALIDATION_ERROR`, `UNAUTHORIZED`, `NOT_FOUND`, `PAYLOAD_TOO_LARGE`, `MODEL_UNAVAILABLE`, `INTEGRATION_ERROR`, `INTEGRATION_CONFIG_ERROR`, `PROCESSING_ERROR`, `INTERNAL_ERROR`.
