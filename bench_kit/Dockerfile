# CPU-only image of the RAG service. Build:  docker build -t ragbench .
# ARG WITH_RAGDEFENDER=0 builds a light image (GUARD=none / mock only) for harness testing.
FROM python:3.10-slim

ARG WITH_RAGDEFENDER=1
ARG RAGDEFENDER_REF=ba2a17efba165d45409114df2d70b030ade1e1b8

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
# Slow-network tolerance for pip (affects the build only).
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10
WORKDIR /app

RUN pip install fastapi "uvicorn[standard]" psutil

# CPU torch first (keeps the image small), then RAGDefender at a pinned commit.
# Two layers so a finished torch download is cached if the second step fails.
RUN if [ "$WITH_RAGDEFENDER" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi
RUN if [ "$WITH_RAGDEFENDER" = "1" ]; then \
      pip install "https://github.com/SecAI-Lab/RAGDefender/archive/${RAGDEFENDER_REF}.zip"; \
    fi

COPY service /app/service

# Pre-download the default embedder at build time so container start does not need internet.
RUN if [ "$WITH_RAGDEFENDER" = "1" ]; then \
      GUARD=ragdefender python -c "from ragdefender import RAGDefender; d=RAGDefender(task_type='single_hop'); d.defend('q',['Paris is the capital of France.','Tokyo is the capital of Japan.','Cairo is the capital of Egypt.'],return_indices=True); print('embedder cached')"; \
    fi

EXPOSE 8000
# ONE worker on purpose: the guard's thread safety is unverified and memory should not be multiplied.
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
