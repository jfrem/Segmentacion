# API de Integración ERP

Los endpoints ERP preservan los nombres de columna originales de SQL Server y las formas JSON esperadas por los consumidores.

## Endpoints (`/api/v1/erp`)

- `GET /api/v1/erp/adjuntos?DisDetNro=<nro>`
  Retorna `{"DisDetNro": ..., "total": N, "data": [...]}` con adjuntos (`DisId`, `DisDetId`, `AdjDisNom`, `AdjDisDoc`, `AdjDisDocUrl`).
- `GET /api/v1/erp/facturas?DisId=<id>&DisDetId=<int>`
  Retorna `{"DisId": ..., "DisDetId": ..., "total": N, "data": [...]}` con facturas ordenadas por `FacNro`.
- `GET /api/v1/erp/dispensaciones/{dis_det_nro}/completa`
  Agrupa adjuntos por `(DisId, DisDetId)` normalizando espacios de `DisId` y consulta en el cliente SOAP la URL (`DocumentoUrl`) de cada factura asociada. Si `DisId` o `DisDetId` viene nulo/vacío, omite la consulta y reporta `FacturasError` sin abortar el resto de grupos. Las llamadas SOAP comparten un plazo total de 30 segundos por respuesta consolidada.
- `PUT /api/v1/erp/dispensaciones/firma`
  Registra la firma validada en SQL Server dentro de una transacción.

Body de `PUT /api/v1/erp/dispensaciones/firma`:

```json
{
  "DisId": "DIS1",
  "DisDetId": 1,
  "DisDetFacFacSec": "FAC1",
  "DisDetFirLong": "<base64>",
  "DisDetFirUsuCre": "UserIA"
}
```

`DisDetFirLong` acepta Base64 puro o un `data:` URI, pero debe decodificar a PNG o JPEG de
maximo 2 MiB; se rechaza antes de decodificar si supera el limite aproximado de Base64.
`DisDetFirUsuCre` tiene entre 1 y 50 caracteres y solo admite letras, digitos, `_`, espacios,
`.`, `@` y `-` (su valor predeterminado es `UserIA`). Si el `UPDATE` no afecta filas, la API
responde `NOT_FOUND`.

Si falta configuración `DB_*`, los endpoints responden `503` con `message_code: "INTEGRATION_CONFIG_ERROR"`.
