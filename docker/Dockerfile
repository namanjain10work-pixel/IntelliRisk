FROM python:3.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-api.txt /tmp/requirements-api.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-api.txt && mkdir -p /app/data/processed
COPY api/main.py api/dashboard_server.py /app/api/
COPY dashboard/index.html /app/dashboard/
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","api.dashboard_server:app","--host","0.0.0.0","--port","8000"]
