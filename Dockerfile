# Fake Review Detection API
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl

# OpenMP runtime needed by LightGBM and XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# The extra index provides CPU-only PyTorch, which avoids several GB of GPU libraries
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Include the TabICLv2 weights (110 MB) so the container works offline
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('jingang/TabICL', 'tabicl-classifier-v2-20260212.ckpt')"
ENV HF_HUB_OFFLINE=1

COPY data/ data/
COPY outputs/models/ outputs/models/
COPY outputs/experiments/ outputs/experiments/
COPY src/ src/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
