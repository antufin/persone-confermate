FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl python3 python3-venv intel-opencl-icd \
 && rm -rf /var/lib/apt/lists/* && python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
# openvino-telemetry viene tolto: l'app non deve mandare dati fuori casa.
RUN pip install --no-cache-dir openvino==2026.5.1 opencv-python-headless==5.1.0.95 aiohttp==3.14.5 paho-mqtt==2.2.0 \
 && pip uninstall -y openvino-telemetry
# D-FINE L (Objects365), licenza Apache-2.0
RUN mkdir /model && curl -fsSL --retry 5 -o /model/model.onnx \
  https://huggingface.co/onnx-community/dfine_l_obj365-ONNX/resolve/main/onnx/model.onnx \
 && echo "cd0dfa92a2e0e2ab3d4a7c2e6252ebc094aa77b67f2f9dc1a010dd350a9a2f3e  /model/model.onnx" | sha256sum -c
# YOLOv8s-pose per i saluti, licenza AGPL-3.0
RUN curl -fsSL --retry 5 -o /model/pose.onnx \
  https://huggingface.co/Xenova/yolov8s-pose/resolve/9dd2818a340ad6682eb38c9d99b6c67dc054da4b/onnx/model.onnx \
 && echo "5c92815cc509a9ccb6a817f4c2816de800092964319ad179a2751eda6df35d83  /model/pose.onnx" | sha256sum -c
COPY app /app
WORKDIR /app
CMD ["python3", "-u", "main.py"]
