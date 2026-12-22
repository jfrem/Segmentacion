"""Request scoped dependencies; concrete factories live in the container."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import Depends, Request

from app.application.ports import ErpRepositoryPort
from app.interfaces.container import Container
from app.settings import Settings

logger = logging.getLogger(__name__)


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


ContainerDep = Annotated[Container, Depends(get_container)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@contextmanager
def repository_session_with_release(
    container: Container,
) -> Iterator[tuple[ErpRepositoryPort, Callable[[], None]]]:
    """Opens the ERP connection inside the handler, after FastAPI validated the request.

    A ``yield`` dependency would connect to SQL Server before parameters and body are
    validated, so an invalid request would cost a connection (or a 502 with the ERP down).
    Yields the repository and an idempotent ``release`` that closes the connection early
    (e.g. before slow SOAP calls); the context exit closes it only if still open.
    """
    connection = container.open_connection()
    closed = False

    def release() -> None:
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            connection.close()
        except Exception as exc:
            logger.error(
                "erp_connection_close_failed",
                extra={
                    "service": "sqlserver",
                    "error_type": type(exc).__name__,
                },
            )

    try:
        yield container.repository_factory(connection), release
    finally:
        release()


@contextmanager
def repository_session(container: Container) -> Iterator[ErpRepositoryPort]:
    """Same as ``repository_session_with_release`` for routes that never release early."""
    with repository_session_with_release(container) as (repository, _release):
        yield repository
