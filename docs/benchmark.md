# Benchmark

El script `scripts/benchmark_golden_set.py` evalúa el pipeline real sobre un directorio de documentos y genera métricas de regresión y latencia.

## Uso

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_golden_set.py `
    --input-dir <carpeta> `
    [--manifest manifiesto.csv] `
    [--baseline batch_summary.json] `
    [--output predictions/benchmark.json] `
    [--limit N]
```

## Formato de manifiesto y salida

- **Manifiesto CSV:** columnas `document_id,expected_status,expected_signatures`.
- **Informe JSON:** distribución por estado, tasa de aciertos frente al manifiesto, diferencias respecto a la línea base, conteo de `out_of_form_region` y latencias P50/P95.
- **Código de salida:** retorna `1` si alguna expectativa del manifiesto falla.

> Los documentos reales pueden contener datos de pacientes: elimina `predictions/` al concluir las pruebas.
