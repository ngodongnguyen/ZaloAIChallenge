#!/usr/bin/env bash
# Inside python:3.11-slim (CPU): torch CPU + matching k2 CPU wheel + icefall at the commit used for training, then export.
set -euo pipefail
apt-get update -qq && apt-get install -y -qq --no-install-recommends curl git libsndfile1 >/dev/null
pip install -q torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
K2=$(curl -s https://k2-fsa.github.io/k2/cpu.html | grep -o 'https://[^"]*k2-[^"/]*cpu\.torch2\.4\.0-cp311-cp311-manylinux[^"]*x86_64\.whl' | tail -1)
echo "k2 wheel: $K2"
pip install -q --no-deps "$K2"
pip install -q onnx==1.16.2 onnxruntime==1.19.2 sentencepiece lhotse kaldialign kaldi-native-fbank numpy soundfile urllib3 requests tensorboard pypinyin graphviz
curl -sL https://codeload.github.com/k2-fsa/icefall/tar.gz/9c966762e058bd7ba79d9da71e42fc06b64b703e | tar xz -C /opt
mv /opt/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e /opt/icefall
python /w/export_gip.py
