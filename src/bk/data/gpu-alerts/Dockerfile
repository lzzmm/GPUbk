FROM python:3.13-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 observer \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin observer
COPY --chown=10001:10001 gpu_occupancy_alerts.py /app/gpu_occupancy_alerts.py
USER 10001:10001
ENTRYPOINT ["python", "-I", "-B", "-u", "/app/gpu_occupancy_alerts.py"]
CMD ["demo"]
