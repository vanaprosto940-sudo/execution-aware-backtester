FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dev]"

# Copy application code
COPY src/ src/
COPY tests/ tests/
COPY data/ data/

# Run tests
RUN python -m pytest tests/ -v --cov=src/exec_backtest --cov-report=term-missing

# Final image
FROM python:3.11-slim

WORKDIR /app

COPY --from=base /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=base /usr/local/bin /usr/local/bin
COPY src/ src/
COPY data/ data/

# Generate synthetic data on startup
CMD ["python", "-c", "from data.generate_synthetic import generate_ohlcv; generate_ohlcv('data/synthetic_ohlcv.parquet')"]
