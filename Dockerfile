FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml .
COPY src ./src

RUN mkdir -p /app/input /app/output /app/processed /app/failed /app/logs /app/cache

ENTRYPOINT ["python", "src/main.py"]
CMD ["--input", "input", "--output", "output", "--config", "config.yaml"]
