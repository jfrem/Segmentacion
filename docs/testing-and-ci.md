# Pruebas, Lint y CI

Las pruebas son completamente deterministas: no requieren red, SQL Server, `.env` ni PDFs reales.

## Comandos locales

```powershell
# Linter y formato (reglas definidas en pyproject.toml)
.\.venv\Scripts\python.exe -m ruff check .

# Suite completa (exigiendo ejecución de pruebas DOM en Node.js)
$env:REQUIRE_NODE='1'
.\.venv\Scripts\python.exe -m pytest -q

# Cobertura de dominio y aplicación (umbral mínimo en CI: 85 %)
.\.venv\Scripts\python.exe -m pytest -q --cov=app/domain --cov=app/application --cov-fail-under=85
```

## Integración continua (`.github/workflows/ci.yml`)

1. Instala `torch` / `torchvision` CPU y dependencias fijadas en `requirements.lock`.
2. Ejecuta `ruff check .`.
3. Ejecuta `pytest` con `REQUIRE_NODE=1` y `--cov-fail-under=85`.
4. Construye la imagen `Dockerfile` si las pruebas pasan.
