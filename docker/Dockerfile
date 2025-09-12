FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && rm -rf /var/lib/apt/lists/*


RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir \
    "fastapi==0.116.0" "uvicorn==0.34.0" \
    "langchain==0.3.0" "langchain-community==0.3.0" "langsmith==0.1.147" \
    "faiss-cpu==1.12.0" "sentence-transformers==2.7.0" "transformers==4.55.4" \
    "pydantic>=2.7,<3" "packaging>=23.2"

ENV PYTHONPATH=/app/src:$PYTHONPATH

COPY src/ /app/src/
COPY src/rag_api.py /app/rag_api.py

CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000"]
