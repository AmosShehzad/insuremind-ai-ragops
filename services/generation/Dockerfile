FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app

RUN pip install --no-cache-dir uv

COPY services/generation/requirements.txt /app/requirements.txt
RUN uv pip install --system --no-cache -r /app/requirements.txt

COPY shared /app/shared
COPY services/generation /app/services/generation

EXPOSE 8003
CMD ["uvicorn", "services.generation.main:app", "--host", "0.0.0.0", "--port", "8003"]
