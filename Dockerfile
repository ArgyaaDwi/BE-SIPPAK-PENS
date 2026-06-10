FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so Docker can cache this layer better.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts.
COPY . .

EXPOSE 8000

# Use host 0.0.0.0 so the service is reachable from outside the container.ini
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
