FROM python:3.14.4-slim AS rust-builder
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust:1.100.1-slim /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.100.1-slim /usr/local/cargo /usr/local/cargo
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev
COPY analytics/constraints.txt /build/
RUN pip install --no-cache-dir "maturin>=1.5,<2" -c /build/constraints.txt
COPY analytics/rust /build/rust
WORKDIR /build/rust
RUN maturin build --release --locked -i python3 --out /wheels

FROM python:3.14.4-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app/analytics
COPY analytics/requirements.txt analytics/constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY --from=rust-builder /wheels /tmp/wheels
RUN pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels
COPY config /app/config
COPY analytics /app/analytics
RUN useradd --system app
USER app
CMD ["python", "-m", "finrisk_analytics.worker"]
