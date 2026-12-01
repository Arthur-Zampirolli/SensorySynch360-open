# PyTorch + CUDA 12.1 (mesma base do sceneUnderstandingModule) para rodar o YOLO na GPU.
# Sem GPU, roda na CPU (ou force com YOLO_DEVICE=cpu).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY ./awsLocalizationModule/requirements.txt ./awsLocalizationModule/requirements-gpu.txt /app/
# numpy fixo em 1.22.4 não tem wheel para o Python 3.11 da imagem; opencv 4.8.1 exige numpy<2.
# ultralytics puxa o opencv-python (com GUI); troca de volta pelo headless.
RUN grep -v '^numpy' requirements.txt > /tmp/req.txt \
 && pip install --no-cache-dir 'numpy<2' -r /tmp/req.txt -r requirements-gpu.txt \
 && pip uninstall -y opencv-python \
 && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.8.1.78
# Pesos do YOLOv8x Open Images V7 fora de /app (que é montado como volume no compose)
RUN mkdir -p /models && cd /models \
 && python -c "from ultralytics.utils.downloads import attempt_download_asset as a; a('yolov8x-oiv7.pt')" \
 && test -s /models/yolov8x-oiv7.pt
# Sem telemetria (sync) nem downloads/instalações automáticas em tempo de execução
RUN yolo settings sync=False
ENV YOLO_OFFLINE=1 YOLO_AUTOINSTALL=false
CMD ["python","awsLocalizationModule/lambda_function.py"]
