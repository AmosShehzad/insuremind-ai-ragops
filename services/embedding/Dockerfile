FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app
ENV FASTEMBED_CACHE_PATH=/models

RUN pip install --no-cache-dir uv

COPY services/embedding/requirements.txt /app/requirements.txt
RUN uv pip install --system --no-cache -r /app/requirements.txt

COPY shared /app/shared
COPY services/embedding /app/services/embedding

RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

EXPOSE 8001
CMD ["uvicorn", "services.embedding.main:app", "--host", "0.0.0.0", "--port", "8001"]
