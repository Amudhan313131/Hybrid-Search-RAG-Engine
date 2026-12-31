FROM python:3.12-slim-trixie AS build
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first: this layer is reused until the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra service --extra filings --no-install-project
COPY README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra service --extra filings --no-editable

FROM python:3.12-slim-trixie
RUN useradd --create-home app && install -d -o app /data
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba
USER app
VOLUME /data
EXPOSE 8000
CMD ["hybridsearch", "serve", "--host", "0.0.0.0", "--service-dir", "/data"]
