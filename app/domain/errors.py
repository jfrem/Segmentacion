"""Errores tipados compartidos entre capas. CONTRATO CONGELADO.

`detail` siempre es apto para mostrarse al cliente: sin rutas, credenciales ni datos personales.
La traduccion a codigos HTTP vive solo en `app/interfaces/api/app_factory.py`.
"""


class AppError(Exception):
    """Base de los errores esperados de la aplicacion."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class InvalidInputError(AppError):
    """Dato de entrada mal formado o semanticamente invalido."""


class PayloadTooLargeError(AppError):
    """El contenido supera el tamano maximo permitido."""


class RecordNotFoundError(AppError):
    """El registro o artefacto solicitado no existe."""


class PdfReadError(AppError):
    """El PDF no se puede abrir, no tiene paginas o no se puede renderizar."""


class ModelUnavailableError(AppError):
    """Falta el archivo de pesos o no se pudo cargar el modelo."""


class ArtifactWriteError(AppError):
    """No se pudo escribir o verificar un artefacto en disco."""


class IntegrationConfigError(AppError):
    """Falta configuracion para usar un servicio externo."""


class IntegrationError(AppError):
    """Un servicio externo (SQL Server, SOAP o Drive) fallo o respondio algo invalido."""

    def __init__(self, detail: str, *, service: str) -> None:
        super().__init__(detail)
        self.service = service
