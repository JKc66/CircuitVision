# --- build stage: compilers + uv, produces /app/.venv -------------------------
FROM python:3.12-slim AS build

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

# Dependencies only, so code changes don't reinstall them. The uv download
# cache lives in a BuildKit cache mount, not in the image.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --- runtime stage: only what the app needs to run ---------------------------
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ngspice \
    libngspice0 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf "$(find /usr/lib /lib -path '*-linux-gnu/libngspice.so.0' -print -quit)" /usr/lib/libngspice.so

WORKDIR /app
COPY --from=build /app/.venv /app/.venv

ENV PATH=/app/.venv/bin:$PATH \
    SPICE_LIB=/usr/share/ngspice/scripts \
    NGSPICE_LIBRARY_PATH=/usr/lib/libngspice.so \
    PYTHONUNBUFFERED=1

# App code. Model weights are not copied: mount ./models at /app/models.
COPY . .

EXPOSE 8000

# FastAPI server + the built Solid.js page (web/dist).
# The legacy Streamlit app runs from the same image: streamlit run app.py
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
