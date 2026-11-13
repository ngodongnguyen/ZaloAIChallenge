# LifeMate — team SOH_12A7. Build context = docker-submit/
#   docker build --target env -t lifemate-env .      # Python env only (used to merge the LoRA)
#   bash build/prepare_models.sh                       # fills code/saved_models + code/third_party
#   docker build -t zac2026-soh_12a7:v1 .
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04 AS env

ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Ho_Chi_Minh \
    UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git ffmpeg libsndfile1 libgl1 libglib2.0-0 tzdata vim && \
    rm -rf /var/lib/apt/lists/*

# Python 3.13 + one venv for ASR and LLM: the versions of the Kaggle runs behind LB 67.58
# (vLLM 0.32.0 / torch 2.13.0+cu130 / transformers 5.19, k2 for Gipformer beam search)
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
COPY requirements.txt /tmp/requirements.txt
RUN uv python install 3.13 && uv venv /opt/venv --python 3.13 && \
    uv pip install --python /opt/venv/bin/python -r /tmp/requirements.txt && \
    uv pip install --python /opt/venv/bin/python --no-deps \
        "https://huggingface.co/csukuangfj2/k2/resolve/main/ubuntu-cuda/1.24.4.dev20260625/k2-1.24.4.dev20260710+cuda13.0.torch2.13.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl" && \
    /opt/venv/bin/python -m ipykernel install --name python3 --display-name "Python 3 (LifeMate)" && \
    ln -sf /opt/venv/bin/python /usr/local/bin/python && ln -sf /opt/venv/bin/jupyter /usr/local/bin/jupyter
# imported by icefall/utils.py (the Kaggle Gipformer notebooks install them too)
RUN uv pip install --python /opt/venv/bin/python pypinyin tensorboard

FROM env
# venv first on PATH (a symlinked /usr/local/bin/python would start the base interpreter, outside the venv)
RUN rm -f /usr/local/bin/python /usr/local/bin/jupyter
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv
COPY code /code
WORKDIR /code
CMD ["/bin/bash", "/code/predict.sh"]
