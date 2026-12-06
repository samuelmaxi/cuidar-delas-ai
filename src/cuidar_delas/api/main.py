import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from cuidar_delas.api.deps import Deps, lifespan, obter_dependencias
from cuidar_delas.api.middleware import RequestIDMiddleware
from cuidar_delas.api.v1.router import api_v1_router
from cuidar_delas.guardrails import DISCLAIMER
from cuidar_delas.llm.fabrica import descricao_llm
from cuidar_delas.relato.transcricao import transcricao_disponivel


def create_app() -> FastAPI:
    load_dotenv()  # chaves de provedores de LLM do .env chegam ao os.environ fora do Docker
    app = FastAPI(title="Cuidar Delas AI", version="1.0.0", lifespan=lifespan)
    app.add_middleware(RequestIDMiddleware)
    app.include_router(api_v1_router, prefix="/api/v1")
    Instrumentator().instrument(app).expose(app, include_in_schema=False)

    @app.exception_handler(RequestValidationError)
    async def entrada_invalida(request: Request, exc: RequestValidationError):
        # `input` traz o corpo inteiro (relato, identificador): não pode ir à auditoria nem à resposta.
        erros = jsonable_encoder([{k: v for k, v in e.items() if k != "input"} for e in exc.errors()])
        analise_id = str(uuid.uuid4())
        # Respeita dependency_overrides (testes) como o Depends faria.
        obter = app.dependency_overrides.get(obter_dependencias, obter_dependencias)
        partes = request.url.path.split("/")
        fluxo = partes[3] if len(partes) > 3 and partes[3] in ("mama", "sop") else None
        obter(request).auditoria.registrar(
            analise_id, "entrada_rejeitada", fluxo, None,
            {"path": request.url.path, "erros": erros})
        return JSONResponse(status_code=422, content={
            "detail": erros, "analise_id": analise_id, "aviso": DISCLAIMER})

    @app.get("/health")
    def health(deps: Deps):
        return {"status": "ok", "llm": descricao_llm(deps.settings),
                "transcricao": transcricao_disponivel(deps.settings)}

    return app


app = create_app()
