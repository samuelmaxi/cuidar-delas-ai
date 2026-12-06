from fastapi import APIRouter

from cuidar_delas.api.v1.auditoria.router import router as auditoria
from cuidar_delas.api.v1.mama.router import router as mama
from cuidar_delas.api.v1.sop.router import router as sop
from cuidar_delas.api.v1.transcricao.router import router as transcricao

api_v1_router = APIRouter()
api_v1_router.include_router(mama, prefix="/mama", tags=["mama"])
api_v1_router.include_router(sop, prefix="/sop", tags=["sop"])
api_v1_router.include_router(transcricao, tags=["transcricao"])
api_v1_router.include_router(auditoria, tags=["auditoria"])
