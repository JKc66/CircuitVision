FROM python:3.12-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install system dependencies first
RUN apt-get update && apt-get install -y \
    ngspice \
    build-essential \
    python3-dev \
    gcc \
    libngspice0 \
    libngspice0-dev \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

ENV SPICE_LIB=/usr/share/ngspice/scripts \
    NGSPICE_LIBRARY_PATH=/usr/lib/libngspice.so \
    PATH=/app/.venv/bin:$PATH

# Python dependencies from the lock file (cached unless pyproject.toml/uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev && \
    ln -sf "$(find /usr/lib /lib -path '*-linux-gnu/libngspice.so' -print -quit)" /usr/lib/libngspice.so

# App code. Model weights are not copied: mount ./models at /app/models.
COPY . .

EXPOSE 8000

# FastAPI server + the built Solid.js page (web/dist).
# The legacy Streamlit app runs from the same image: streamlit run app.py
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
