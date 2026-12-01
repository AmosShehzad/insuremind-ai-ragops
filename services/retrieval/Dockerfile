FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app

RUN pip install --no-cache-dir uv

COPY services/retrieval/requirements.txt /app/requirements.txt
RUN uv pip install --system --no-cache -r /app/requirements.txt

COPY shared /app/shared
COPY services/retrieval /app/services/retrieval

EXPOSE 8002
CMD ["uvicorn", "services.retrieval.main:app", "--host", "0.0.0.0", "--port", "8002"]
