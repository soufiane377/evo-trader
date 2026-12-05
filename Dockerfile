# Evo Trader web service: dashboard + evolution engine in one container.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 DATA_DIR=/data
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p /data

# If the host can mount persistent storage, mount it at /data so runs survive redeploys.
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"

# Docker sends SIGTERM on stop/redeploy: the service saves and resumes the run after restart.
STOPSIGNAL SIGTERM
CMD ["python", "server.py"]
