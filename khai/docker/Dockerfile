FROM nvidia/cuda:13.2.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Ho_Chi_Minh PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev build-essential \
        libsndfile1 ffmpeg libgl1 libglib2.0-0 vim tzdata \
    && rm -rf /var/lib/apt/lists/* && ln -sf /usr/bin/python3 /usr/bin/python

COPY requirements.txt /code/requirements.txt
RUN pip install --ignore-installed -r /code/requirements.txt && pip freeze > /code/requirements.lock

# weights (fine-tuned only: Qwen3.5-4B with the LoRA merged, PhoWhisper-large FT, Gipformer FT as ONNX)
COPY saved_models/gipformer /code/saved_models/gipformer
COPY saved_models/whisper /code/saved_models/whisper
COPY saved_models/qwen35 /code/saved_models/qwen35

COPY lifemate /code/lifemate
COPY predict.py predict.sh start_jupyter.sh predict_notebook.ipynb README.md /code/
COPY training_code /code/training_code
RUN chmod +x /code/predict.sh /code/start_jupyter.sh
WORKDIR /code
CMD ["/bin/bash", "/code/predict.sh"]
