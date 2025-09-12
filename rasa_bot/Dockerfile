FROM rasa/rasa-sdk:3.6.2

WORKDIR /app
RUN mkdir -p /app/pkgs
ENV PIP_TARGET=/app/pkgs \
    PYTHONPATH=/app:/app/pkgs:$PYTHONPATH \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --target $PIP_TARGET requests

COPY --chown=1001:0 ./actions /app/actions


