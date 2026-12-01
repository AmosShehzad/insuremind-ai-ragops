FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app

RUN pip install --no-cache-dir uv

COPY services/mock_llm/requirements.txt /app/requirements.txt
RUN uv pip install --system --no-cache -r /app/requirements.txt

COPY shared /app/shared
COPY services/mock_llm /app/services/mock_llm

EXPOSE 8005
CMD ["uvicorn", "services.mock_llm.main:app", "--host", "0.0.0.0", "--port", "8005"]
