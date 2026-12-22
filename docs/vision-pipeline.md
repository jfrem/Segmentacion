# Pipeline de visión y extracción

El caso de uso `ProcessDocumentUseCase` (`app/application/process_document.py`) procesa cada página de forma aislada y selecciona el mejor resultado multipágina.

## Etapas por página

1. **Lectura y rasterizado (`PyMuPdfDocumentService`)**:
   - **PDF**: obtiene señales nativas (`page_count`, `image_count`, `vector_object_count`, `has_text`), texto embebido y rasteriza a RGB (`pdf_dpi=200`, lado máximo `2800`).
   - **Imágenes (`PNG`, `JPEG`, `TIFF`)**: decodificación con `cv2.imreadmulti(..., cv2.IMREAD_COLOR)` (incluye TIFF multipágina) y escalado proporcional solo si supera `pdf_max_dimension`. El adaptador no aplica una transformación EXIF explícita.
2. **Validación documental**:
   - En `document_mode="strict_acta"` (por defecto), `YoloDocumentClassifier` clasifica en `ACTA_ENTREGA`, `ACTA_MOMENTOS` o `UNKNOWN`, con rescate por recorte de formulario en escaneos con márgenes amplios o rotaciones.
   - En `document_mode="generic"`, se omite el clasificador (`document_type="GENERIC"`) y se extrae cualquier firma o sello detectado.
3. **Calidad y orientación (`evaluate_quality` + `OrientationNormalizer`)**: evalúa nitidez, iluminación, resolución y corrige giros de `90°`, `180°` o `270°`.
4. **Decisión y reintentos (`DecisionPolicy`)**: filtra por región del acta (solo en `strict_acta`), resuelve duplicados/conflictos entre `Firma`, `Sello` y `Datos_Manuscritos`, y reintenta sobre recorte del acta o con umbral de soporte (`0.10`) si hace falta.
5. **Extracción limpia (`MaskProcessor` + `StampSeparator`)**:
   - Expande horizontalmente dentro de la celda cuando el recorte queda truncado por divisores.
   - Aísla columnas de tabla, elimina bordes de tabla preservando cruces de tinta manuscrita, separa trazos superpuestos a sellos (color, densidad o U-Net) y filtra texto impreso residual en cabecera/pie.
   - Compone RGBA con descontaminación de fondo y recorta al contenido real de tinta.
6. **Validación PNG (`validate_rgba`)**: exige dimensiones mínimas, tinta suficiente (`>= 60` px), transparencia (`>= 0.25`) y rechaza barras residuales o líneas puras de texto impreso (`printed_text_only`).
7. **Persistencia (`LocalArtifactStore`)**: guarda `<doc>_page_<n>_<idx>_<clase>_mask.png` y `_segmented.png`, más `metadata.json`, con limpieza automática por TTL (`predictions_ttl_seconds`).
