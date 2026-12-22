# Modelos ML

Los pesos se cargan de forma perezosa. El `lifespan` los calienta al arrancar cuando
`WARMUP_MODELS=true`; `/ready` siempre intenta calentar cualquier modelo que aún no esté
`loaded`, incluso si el calentamiento inicial está desactivado. Los modelos comparten caché por
ruta resuelta.

| Archivo | Adaptador | Rol |
| :--- | :--- | :--- |
| `models/doc_classifier_v1.pt` | `YoloDocumentClassifier` | Clasifica páginas en `entrega` (`ACTA_ENTREGA`), `moments` (`ACTA_MOMENTOS`) o `unknown` (`UNKNOWN`). |
| `models/signature_v3_seg.pt` | `YoloSignatureDetector` | Detecta y segmenta `Acta_Entrega`, `Acta_Momentos`, `Firma`, `Sello` y `Datos_Manuscritos`. |
| `models/ink_separator_unet.pt` | `UNetInkSeparator` | Red U-Net auxiliar para separar trazos manuscritos superpuestos a sellos o texto impreso de pie. |

## Ciclo de vida y concurrencia

- Estados observables en `ModelState`: `loaded`, `not_loaded`, `missing`, `error`.
- `YoloDocumentClassifier` y `YoloSignatureDetector` comparten el gestor `_YoloModelSlot` (`app/infrastructure/ml/_yolo_loader.py`) manteniendo candados de inferencia (`_PREDICT_LOCK`) independientes.
- Toda inferencia en la API se ejecuta dentro de `InferenceExecutor` (`MAX_CONCURRENT_INFERENCES`), nunca sobre el bucle de eventos de `asyncio`.
- Si `models/ink_separator_unet.pt` no está disponible, `StampSeparator` recurre de forma automática a heurísticas deterministas de color, densidad y estructura sin fallar el pipeline.
