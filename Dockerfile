# Compute server image (CPU).  Build & run on Windows with Docker Desktop (WSL2 backend):
#   docker compose up --build
# Note: Docker Desktop forwards UDP through its user-space proxy, which adds ~0.5-2 ms and some
# jitter; for the latency-audited demo run the server natively (README, "Windows quick start").
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt pytest
COPY daredevil ./daredevil
COPY training ./training
COPY tools ./tools
COPY configs ./configs
COPY tests ./tests
COPY pyproject.toml README.md ./

# 9100/udp phone stream + clock sync, 8080/tcp visualiser, 9101/tcp COLLECT-mode camera frames
EXPOSE 9100/udp 8080/tcp 9101/tcp
VOLUME ["/app/sessions", "/app/calibration", "/app/models"]
CMD ["python", "-m", "daredevil", "serve"]
