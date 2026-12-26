FROM python:3.14.4-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app/analytics
COPY analytics/requirements.txt analytics/constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY config /app/config
COPY analytics /app/analytics
RUN useradd --system app
USER app
CMD ["python", "-m", "finrisk_analytics.worker"]
