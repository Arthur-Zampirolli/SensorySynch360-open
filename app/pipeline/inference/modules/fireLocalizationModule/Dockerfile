# PyTorch + CUDA 12.1 (mesma base do sceneUnderstandingModule) para rodar o YOLO na GPU.
# Sem GPU, yolo_backend cai para OpenCV DNN na CPU (ou force com YOLO_DEVICE=cpu).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY ./fireLocalizationModule/requirements.txt /app/
# numpy fixo em 1.22.4 não tem wheel para o Python 3.11 da imagem; opencv 4.8.1 exige numpy<2
RUN grep -v '^numpy' requirements.txt > /tmp/req.txt && pip install --no-cache-dir 'numpy<2' -r /tmp/req.txt
CMD ["python","fireLocalizationModule/lambda_function.py"]
