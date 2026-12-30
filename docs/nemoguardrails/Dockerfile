ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS build
USER 0
WORKDIR /build
ENV PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock install_overlay.py ./
COPY wheels/ ./wheels/
RUN python -m venv /opt/venv && /opt/venv/bin/python -m pip install --no-cache-dir --no-index --only-binary=:all: --find-links=/build/wheels --require-hashes -r requirements.lock && /opt/venv/bin/python -m pip check && /opt/venv/bin/python install_overlay.py

FROM ${BASE_IMAGE}
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY src/ /app/src/
COPY config/ /app/config/
COPY tests/smoke.py /app/tests/smoke.py
ENV PYTHONPATH=/app/src NEMO_GUARDRAILS_IORAILS_ENGINE=1 NEMO_GUARDRAILS_NO_USAGE_STATS=1 NEMO_GUARDRAILS_DISABLE_CHAT_UI=true HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp RAILS_PATH=/app/config
USER 10001:10001
RUN ["/opt/venv/bin/python", "/app/tests/smoke.py"]
EXPOSE 8000
ENTRYPOINT ["/opt/venv/bin/python","-m","uvicorn","serve:app","--host","0.0.0.0","--port","8000"]
