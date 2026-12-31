# syntax=docker/dockerfile:1.7

FROM ghcr.io/astral-sh/uv:0.9.2 AS uv-bin

FROM python:3.11-slim AS agy-cli
ARG TARGETARCH=amd64
RUN python -c "\
import hashlib, os, tarfile, urllib.request; \
arch = os.environ.get('TARGETARCH', 'amd64'); \
assets = { \
    'amd64': ('https://storage.googleapis.com/antigravity-public/antigravity-cli/1.6.1-5833254750781440/linux-x64/cli_linux_x64.tar.gz', '30b9f46b8d3574f6b264ea4599d98ef026e32b46e0bcb1605221d8e2796968adf7ab5e5fafefde73719bca5fc3cc481fdc2716061d0463c76961533e3ebcf2c0'), \
    'arm64': ('https://storage.googleapis.com/antigravity-public/antigravity-cli/1.6.1-5833254750781440/linux-arm/cli_linux_arm64.tar.gz', '285b61051acd1d6ff45caf837e7ec8c967fd19ebaae3f9f497f1e1518d90c7eed0cff59a5d210d59f52488655868e405f4fef4cd3d9c9908cd7288edf75cd474'), \
}; \
assert arch in assets, f'unsupported arch: {arch}'; \
url, expected = assets[arch]; \
tmp = '/tmp/agy.tar.gz'; \
urllib.request.urlretrieve(url, tmp); \
digest = hashlib.sha512(open(tmp, 'rb').read()).hexdigest(); \
assert digest == expected, f'sha512 mismatch: {digest}'; \
tf = tarfile.open(tmp, 'r:gz'); \
member = next(m for m in tf.getmembers() if m.isfile() and os.path.basename(m.name) == 'antigravity'); \
src = tf.extractfile(member); \
assert src is not None; \
open('/usr/local/bin/agy', 'wb').write(src.read()); \
tf.close(); \
os.chmod('/usr/local/bin/agy', 0o755); \
os.remove(tmp)"

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HL_DATA_DIR=/app/data \
    HL_DATA_ROOT=/app/data/paper \
    PYTHONPATH=/app/src \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY --from=uv-bin /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev \
    && useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/paper /app/data/raw \
    && chown -R appuser:appuser /app/data

FROM base AS backend

# No scripts/: the read-only API never runs them (every script service uses the worker image).
COPY --chown=appuser:appuser config ./config
COPY --chown=appuser:appuser src ./src
# Every scheduled job is a new process that keeps no bytecode (PYTHONDONTWRITEBYTECODE): compile the package once, now.
# By hash and not by time: the bytecode holds whatever happens to file times, and an edited file is never ignored.
RUN python -m compileall -q --invalidation-mode checked-hash src

ARG BUILD_SHA=dev
ARG BUILT_AT=""

ENV HL_BUILD_SHA=$BUILD_SHA \
    HL_BUILT_AT=$BUILT_AT

LABEL org.opencontainers.image.revision=$BUILD_SHA \
      org.opencontainers.image.created=$BUILT_AT \
      org.opencontainers.image.title="hyperliquid-quant-defi-backend"

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=4 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

# Trust X-Forwarded-* only from the private networks nginx itself trusts (docker/nginx.conf set_real_ip_from).
CMD ["uvicorn", "hl_quant.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"]

FROM base AS worker

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev --extra testnet

COPY --from=agy-cli /usr/local/bin/agy /usr/local/bin/agy
# A new named volume takes the owner of the image directory it is mounted on.
RUN mkdir -p /home/appuser/.gemini /app/backups \
    && chown -R appuser:appuser /home/appuser/.gemini /app/backups \
    && /usr/local/bin/agy --version

COPY --chown=appuser:appuser config ./config
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser src ./src
RUN python -m compileall -q --invalidation-mode checked-hash src

ARG BUILD_SHA=dev
ARG BUILT_AT=""

ENV HL_BUILD_SHA=$BUILD_SHA \
    HL_BUILT_AT=$BUILT_AT

LABEL org.opencontainers.image.revision=$BUILD_SHA \
      org.opencontainers.image.created=$BUILT_AT \
      org.opencontainers.image.title="hyperliquid-quant-defi-worker"

USER appuser

HEALTHCHECK --interval=60s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json, sys, datetime as d; s=json.load(open('/app/data/paper/hl_worker_status.json')); hb=d.datetime.strptime(s['heartbeat_utc'], '%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=d.timezone.utc); sys.exit(0 if (d.datetime.now(d.timezone.utc) - hb).total_seconds() < 300 else 1)"

CMD ["python", "-m", "hl_quant.scheduler"]
