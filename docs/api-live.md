# Detección en vivo (`WS /ws/detect`) y Consola Web

## WebSocket `/ws/detect`

- **Autenticación:** cuando `AUTH_ENABLED=true`, acepta `?api_key=...`, `X-API-Key` o `Authorization: Bearer`.
- **Seguridad de origen:** valida la cabecera `Origin` contra `CORS_ALLOWED_ORIGINS` o el `Host` actual; orígenes no permitidos se cierran con código `1008`.
- Si no se envía `Origin`, la conexión se permite; esto cubre clientes no basados en navegador.
- **Límites por frame:** máximo `4,000,000` caracteres (`1009` si excede) y decodificación de cabecera PNG/JPEG hasta `10,000,000` píxeles antes de entrar al pool de inferencia.
- **Estabilidad temporal (`LiveDetectionPolicy`):** cada conexión mantiene su propio `LiveStabilityTracker` (ventana `5`, mínimo `3` coincidencias por IoU `0.35`), emitiendo `live_status`: `SIGNATURE_FOUND`, `DOCUMENT_FOUND`, `UNSTABLE`, `LOW_QUALITY_FRAME` o `NO_DOCUMENT`.
- Los frames deben ser mensajes de texto Base64 (puro o con prefijo `data:`) de PNG/JPEG. Los
  mensajes binarios, Base64 inválido o cabeceras que superen el límite de píxeles reciben
  `{"error":"Invalid image format"}`; un frame demasiado grande cierra con `1009`.

## Consola Web (`app/interfaces/static/`)

- Servida en `GET /` con CSP estricta (`script-src 'self'`, sin scripts inline ni `innerHTML`).
- Permite consultar dispensaciones ERP, previsualizar adjuntos/facturas SOAP, enviar PDFs locales o capturas de cámara al pipeline y guardar la firma resultante en el ERP verificando correspondencia exacta con el grupo activo.
