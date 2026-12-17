FROM python:3.12-slim

WORKDIR /src/new_ai_agent

RUN useradd --create-home appuser && chown appuser:appuser /src/new_ai_agent

RUN pip install uv

COPY --chown=appuser:appuser pyproject.toml .
COPY --chown=appuser:appuser uv.lock* .
COPY --chown=appuser:appuser README.md .
COPY --chown=appuser:appuser src ./src

USER appuser

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv","run","--no-sync","uvicorn","news_ai_agent.main:app","--host","0.0.0.0","--port","8000"]
