"""Versioned ERP routes preserving column names and response shapes."""

from typing import Annotated

from fastapi import APIRouter, Path, Query

from app.application.erp_use_cases import (
    QueryDispensacionUseCase,
    RegisterSignatureInErpUseCase,
    clean_required,
)
from app.interfaces.api.deps import (
    ContainerDep,
    repository_session,
    repository_session_with_release,
)
from app.interfaces.api.schemas import ActualizarFirmaRequest

router = APIRouter(prefix="/api/v1/erp", tags=["ERP"])


@router.get("/adjuntos")
def get_adjuntos(
    DisDetNro: Annotated[str, Query(min_length=1, max_length=100)],
    container: ContainerDep,
) -> dict:
    number = clean_required(DisDetNro, "DisDetNro")
    with repository_session(container) as repository:
        data = QueryDispensacionUseCase(repository, container.soap).adjuntos(number)
    return {"DisDetNro": number, "total": len(data), "data": data}


@router.get("/facturas")
def get_facturas(
    DisId: Annotated[str, Query(min_length=1, max_length=120)],
    DisDetId: Annotated[int, Query(ge=1)],
    container: ContainerDep,
) -> dict:
    dis_id = clean_required(DisId, "DisId")
    with repository_session(container) as repository:
        data = QueryDispensacionUseCase(repository, container.soap).facturas(dis_id, DisDetId)
    return {"DisId": dis_id, "DisDetId": DisDetId, "total": len(data), "data": data}


@router.get("/dispensaciones/{dis_det_nro}/completa")
def get_completa(
    dis_det_nro: Annotated[str, Path(min_length=1, max_length=100)],
    container: ContainerDep,
) -> dict:
    number = clean_required(dis_det_nro, "DisDetNro")
    with repository_session_with_release(container) as (repository, release):
        data = QueryDispensacionUseCase(
            repository, container.soap, release_repository=release
        ).completa(number)
    return {"DisDetNro": number, "total": len(data), "data": data}


@router.put("/dispensaciones/firma")
def put_firma(payload: ActualizarFirmaRequest, container: ContainerDep) -> dict:
    with repository_session(container) as repository:
        return RegisterSignatureInErpUseCase(repository).execute(
            payload.DisId,
            payload.DisDetId,
            payload.DisDetFacFacSec,
            payload.DisDetFirLong,
            payload.DisDetFirUsuCre,
        )
