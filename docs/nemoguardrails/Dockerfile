ARG DOCKER_REGISTRY=internal.domain.net/docket-registry-proxy
# Use matching Python 3.12 and Debian variants in both stages.
ARG BUILDER_IMAGE=library/python:3.12
ARG RUNTIME_IMAGE=library/python:3.12

FROM ${DOCKER_REGISTRY}/${BUILDER_IMAGE} AS builder
USER 0

# Local build inputs only. Use a credential-free pip.conf and public CA certificates.
COPY certs/ /opt/certs/
COPY pip.conf /etc/pip.conf
COPY sources.list /etc/apt/sources.list

WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock install_overlay.py ./
RUN unset PIP_NO_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL && \
    python -m venv /opt/venv && \
    PIP_CONFIG_FILE=/etc/pip.conf /opt/venv/bin/python -m pip install \
        --no-cache-dir --only-binary=:all: --require-hashes -r requirements.lock && \
    /opt/venv/bin/python -m pip check && \
    /opt/venv/bin/python install_overlay.py

FROM ${DOCKER_REGISTRY}/${RUNTIME_IMAGE} AS runtime
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# Fail the build if an entrypoint dependency is missing from the build context.
COPY src/serve.py src/dtgpt_vectorscan.py /app/src/
COPY tools/bench_db.py /app/tools/bench_db.py

ENV PYTHONPATH=/app/src \
    NEMO_GUARDRAILS_IORAILS_ENGINE=1 \
    NEMO_GUARDRAILS_NO_USAGE_STATS=1 \
    NEMO_GUARDRAILS_DISABLE_CHAT_UI=true \
    HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    RAILS_PATH=/config

USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["/opt/venv/bin/python", "/app/src/serve.py"]
CMD ["server"]
