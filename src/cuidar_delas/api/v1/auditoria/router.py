from typing import Annotated

from fastapi import APIRouter, Query

from cuidar_delas.api.deps import Deps

router = APIRouter()


@router.get("/auditoria")
def listar_auditoria(deps: Deps, n: Annotated[int, Query(ge=1, le=500)] = 50):
    return deps.auditoria.ultimas(n)
