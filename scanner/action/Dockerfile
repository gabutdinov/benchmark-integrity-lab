FROM python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7
WORKDIR /app
COPY action/requirements.txt /app/
RUN python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt
COPY benchmark_integrity/*.py /app/benchmark_integrity/
COPY action/worker.py /app/
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 65532:65532
ENTRYPOINT ["python", "-B", "/app/worker.py"]
