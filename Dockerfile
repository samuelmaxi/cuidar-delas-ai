# Imagem única: o compose usa a mesma para `api` (uvicorn) e `ui` (streamlit).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

COPY models ./models
COPY knowledge ./knowledge
COPY data/sop ./data/sop
COPY ui ./ui
COPY .streamlit ./.streamlit

RUN useradd --create-home app && mkdir logs && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "cuidar_delas.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
