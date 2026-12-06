# syntax=docker/dockerfile:1
# Yubi Bond Pricing Engine - reproducible runtime image.
#   * base image pinned by tag AND multi-arch digest (amd64 + arm64)
#   * every Python dependency pinned by version AND sha256 hash (requirements.lock)
#   * wheels only (no compiler, no network-dependent source builds), non-root user
FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first for layer caching; --require-hashes fails the build on any drift.
COPY requirements.lock ./
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 engine \
 && mkdir -p /app/out /app/reports \
 && chown -R engine:engine /app
USER engine

EXPOSE 8000
HEALTHCHECK NONE

# docker run IMAGE              -> price the sample book end-to-end (writes /app/out)
# docker run IMAGE verify       -> full automated test suite (unit, invariant, parity, stress)
# docker run IMAGE bench        -> throughput / latency benchmark
# docker run -p 8000:8000 IMAGE serve --host 0.0.0.0   -> dashboard + JSON API
ENTRYPOINT ["python", "-m", "bond_engine"]
CMD ["run"]
