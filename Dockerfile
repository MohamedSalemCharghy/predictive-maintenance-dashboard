FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /home/appuser/app

RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential postgresql-client && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser . .
RUN mkdir -p /home/appuser/app/logs /home/appuser/app/backups

USER appuser

EXPOSE 8501

HEALTHCHECK CMD python3 ops.py healthcheck || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
