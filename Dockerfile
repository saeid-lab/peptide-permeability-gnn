FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Minimal system libs required by RDKit drawing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first, then lightweight runtime dependencies
COPY app/requirements.txt /app/app/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/app/requirements.txt

# Copy only runtime app code, trained weights (201 KB), and benchmark figures
COPY app/ /app/app/
COPY models/gnn_best.pt /app/models/gnn_best.pt
COPY figures/gnn_parity.png /app/figures/gnn_parity.png
COPY figures/gnn_training_curve.png /app/figures/gnn_training_curve.png

EXPOSE 8080

CMD ["sh", "-c", "streamlit run app/app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
