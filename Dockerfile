# Dockerfile
# -----------------------------
# Dockerfile for the enhanced FastAPI notification service
# Build with: docker build -t cns-enhanced:latest .
# -----------------------------

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VIRTUALENVS_CREATE=false

WORKDIR /app

# system deps for aiosmtplib (if used) and redis client
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# copy project
COPY . /app

# install runtime deps
RUN pip install --upgrade pip
RUN pip install fastapi uvicorn[standard] httpx jinja2 aiosmtplib redis python-dotenv twilio sqlalchemy[asyncio] asyncpg alembic pydantic

EXPOSE 8000

CMD ["uvicorn", "cns_complete_app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]