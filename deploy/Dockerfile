FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEEPFACE_BACKEND_ENGINE=onnx \
    DEEPFACE_ONNX_PROVIDERS=cpu \
    DEEPFACE_HOME=/home/deepface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 deepface

WORKDIR /app
COPY requirements_web.txt deploy/constraints-linux.txt /tmp/dependencies/
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    -c /tmp/dependencies/constraints-linux.txt \
    -r /tmp/dependencies/requirements_web.txt \
    && python -m pip check

COPY LICENSE THIRD_PARTY_NOTICES.md ./
COPY webapp/ ./webapp/

USER deepface
# Preload the two redistributable model files for offline startup.
RUN python -c "from webapp.main import warm_up_source_models; warm_up_source_models()" \
    && printf '%s\n' \
        '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  /home/deepface/.deepface/weights/face_detection_yunet_2023mar.onnx' \
        '4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9  /home/deepface/.deepface/weights/facial_expression_recognition_mobilefacenet_2022july.onnx' \
        | sha256sum --check -

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--no-access-log"]
