ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS build
USER 0
WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock install_overlay.py ./
# Supply the internal index only for installation. Keep credentials out of layers.
RUN --mount=type=secret,id=pip_conf,target=/etc/pip.conf,required=true \
    unset PIP_NO_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL && \
    python -m venv /opt/venv && \
    PIP_CONFIG_FILE=/etc/pip.conf /opt/venv/bin/python -m pip install \
        --no-cache-dir --only-binary=:all: --require-hashes -r requirements.lock
RUN /opt/venv/bin/python -m pip check && /opt/venv/bin/python install_overlay.py

FROM ${BASE_IMAGE}
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY src/ /app/src/
ENV PYTHONPATH=/app/src \
    NEMO_GUARDRAILS_IORAILS_ENGINE=1 \
    NEMO_GUARDRAILS_NO_USAGE_STATS=1 \
    NEMO_GUARDRAILS_DISABLE_CHAT_UI=true \
    HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    RAILS_PATH=/config
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["/opt/venv/bin/python", "/app/src/serve.py"]
CMD ["server"]
