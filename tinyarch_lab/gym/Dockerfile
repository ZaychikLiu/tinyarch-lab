# Hardened multi-stage runtime for TinyArch Lab Signed Research Gym.
# Base image is pinned to an immutable @sha256 digest for reproducible builds;
# PIP_NO_CACHE_DIR=1 and --no-cache-dir avoid non-deterministic wheel caches in layers.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

LABEL org.opencontainers.image.title="TinyArch Lab Signed Research Gym" \
      org.opencontainers.image.description="Sandboxed runtime for TinyArch Lab compute-matched verification" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.source="https://github.com/ZaychikLiu/tinyarch-lab" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    HOME=/tmp \
    TMPDIR=/tmp

RUN groupadd --gid 65532 tinyarch && \
    useradd --uid 65532 --gid 65532 --no-create-home --shell /usr/sbin/nologin tinyarch && \
    mkdir -p /opt/tinyarch-lab /workspace /workspace/plugin && \
    chown -R 65532:65532 /workspace

WORKDIR /opt/tinyarch-lab
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md /opt/tinyarch-lab/
COPY tinyarch_lab /opt/tinyarch-lab/tinyarch_lab
COPY configs /opt/tinyarch-lab/configs

# Pin pip and bound torch for reproducible multi-arch (amd64/arm64) CPU builds
# without platform-specific wheel hashes; website/docs JS dependencies use npm lockfiles.
RUN python -m pip install --no-cache-dir "pip==26.3" && \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.7.0" && \
    python -m pip install --no-cache-dir ".[interop]" && \
    chmod -R a+rX /opt/tinyarch-lab

HEALTHCHECK --interval=60s --timeout=10s --start-period=10s --retries=3 \
    CMD ["python3", "-m", "tinyarch_lab", "check-public", "--root", "/opt/tinyarch-lab"]

FROM base AS worker
USER 65532:65532
WORKDIR /workspace
ENTRYPOINT ["python3", "-m", "tinyarch_lab"]
CMD ["doctor"]

FROM base AS verifier
USER 65532:65532
WORKDIR /workspace
ENTRYPOINT ["python3", "-m", "tinyarch_lab"]
CMD ["gym-demo"]
