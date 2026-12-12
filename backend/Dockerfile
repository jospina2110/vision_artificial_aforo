# syntax=docker/dockerfile:1

############################ Etapa 1: exportar YOLO11n -> ONNX ############################
FROM python:3.11-slim AS exporter
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# PyTorch CPU + Ultralytics SOLO existen en esta etapa; nunca llegan a la imagen final
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install ultralytics onnx onnxslim onnxruntime
WORKDIR /export
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=640, opset=12, simplify=False, dynamic=False)" \
    && test -f yolo11n.onnx && ls -lh yolo11n.onnx

############################ Etapa 2: runtime liviano ############################
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    PORT=8080 OMP_NUM_THREADS=1 MODEL_PATH=/app/yolo11n.onnx
WORKDIR /app

COPY requirements.txt .
# supervision arrastra opencv-python (con GUI): se desinstala y se deja SOLO la variante headless.
# Además se verifica que torch/ultralytics no estén presentes (ahorra ~65% de RAM y acelera el arranque en frío).
RUN pip install -r requirements.txt \
    && pip uninstall -y opencv-python opencv-contrib-python \
    && pip install --force-reinstall --no-deps "opencv-python-headless>=4.9,<5" \
    && pip uninstall -y torch torchvision ultralytics 2>/dev/null || true \
    && python -c "import cv2, supervision, onnxruntime; print('cv2', cv2.__version__)" \
    && if pip list 2>/dev/null | grep -iE '^(torch|torchvision|ultralytics) '; then echo 'ERROR: paquetes pesados presentes'; exit 1; fi \
    && find /usr/local -depth -type d -name '__pycache__' -exec rm -rf {} + \
    && rm -rf /root/.cache

COPY --from=exporter /export/yolo11n.onnx /app/yolo11n.onnx
COPY config.py models.py main.py ./
COPY services ./services
COPY static ./static

RUN useradd --system --uid 10001 appuser && chown -R appuser /app
USER appuser

# Un solo worker: el estado de ByteTrack vive en RAM (max-instances=1)
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 75 --no-access-log
