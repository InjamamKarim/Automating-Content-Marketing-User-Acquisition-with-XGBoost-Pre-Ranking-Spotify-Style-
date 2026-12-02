FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY configs/ ./configs/
COPY src/ ./src/
RUN pip install --no-cache-dir -e . --no-deps

ENTRYPOINT ["python", "-m", "spotify_prerank"]
