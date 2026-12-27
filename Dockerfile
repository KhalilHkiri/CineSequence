FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.13.11
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Only what the app needs: no PyTorch and no test tools.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project --no-cache

COPY src/ src/
COPY --from=frontend /frontend/dist frontend/dist
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 HOST=0.0.0.0 METRICS_PORT=9000

# MovieLens and the TMDB answers are downloaded here at runtime. The image contains no data.
RUN useradd --create-home app && mkdir data && chown app data
USER app
VOLUME /app/data
EXPOSE 8000 9000
HEALTHCHECK --start-period=120s --start-interval=2s --interval=30s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"]
CMD ["python", "-m", "cinesequence.api"]
