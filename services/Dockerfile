FROM python:3.11.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements-services.lock /app/requirements-services.lock
RUN pip install --no-cache-dir -r requirements-services.lock
COPY services /app/services
CMD ["uvicorn", "services.gateway:app", "--host", "0.0.0.0", "--port", "8090"]
