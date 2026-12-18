FROM python:3.12-slim

WORKDIR /bench
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/bench

COPY pyproject.toml README.md /bench/
COPY quant_alloc_bench /bench/quant_alloc_bench

RUN pip install --no-cache-dir numpy pydantic

# Network-isolated default entrypoint runs the deterministic baseline pilot.
CMD ["python", "-m", "quant_alloc_bench.run_pilot"]
