# Imagem única: o compose usa a mesma para `api` (uvicorn) e `ui` (streamlit).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Dependências primeiro: esta camada só é refeita se pyproject/uv.lock mudarem.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home app && mkdir logs && chown app:app logs
COPY --chown=app:app models ./models
COPY --chown=app:app knowledge ./knowledge
COPY --chown=app:app ui ./ui
COPY --chown=app:app .streamlit ./.streamlit
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "cuidar_delas.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
