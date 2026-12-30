FROM python:3.12-slim

WORKDIR /workspace
COPY environment/requirements-lock.txt /tmp/requirements-lock.txt
RUN pip install --no-cache-dir -r /tmp/requirements-lock.txt
COPY environment/repo /workspace/repo
WORKDIR /workspace/repo
CMD ["pytest", "-q"]
