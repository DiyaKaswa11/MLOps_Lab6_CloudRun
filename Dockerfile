FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Install packages before copying code, so code changes do not reinstall packages
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Run as a regular user instead of root
RUN useradd --create-home --uid 1000 appuser
COPY app.py .
COPY model ./model
USER appuser

# Cloud Run tells the container which port to use through $PORT (8080 by default)
ENV PORT=8080
EXPOSE 8080

# Shell form so $PORT is read at start-up; exec makes gunicorn the main process,
# so it receives Cloud Run's shutdown signal. timeout 0 lets Cloud Run manage timeouts.
CMD ["sh", "-c", "exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 app:app"]
