FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git libnuma1 && \
    rm -rf /var/lib/apt/lists/*

# Writable dirs for matplotlib and HF cache
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV HF_HOME=/tmp/hf_cache
ENV PYTHONUNBUFFERED=1
ENV VLLM_NO_USAGE_STATS=1
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Install runtime dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# App code
COPY . .

# Create writable dirs AFTER copy
RUN mkdir -p /app/models /app/outputs /app/logs /app/eval_logs /tmp/matplotlib /tmp/hf_cache && \
    chmod -R 777 /app/models /app/outputs /app/logs /app/eval_logs /tmp/matplotlib /tmp/hf_cache /app

RUN pip install --no-cache-dir streamlit==1.28.0 plotly==5.17.0

COPY dashboard/ ./dashboard/

EXPOSE 7860 8501

RUN echo '#!/bin/bash\n\
streamlit run dashboard/app.py --server.port 8501 --server.headless true &\n\
python app.py' > /app/start.sh && chmod +x /app/start.sh

CMD ["/app/start.sh"]
