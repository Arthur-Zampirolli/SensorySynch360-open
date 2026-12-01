# Imagem com PyTorch + CUDA 12.1 (driver NVIDIA >= 530). Também roda em CPU com SCENE_DEVICE=cpu.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY ./sceneUnderstandingModule/requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python","sceneUnderstandingModule/lambda_function.py"]
