#!/bin/bash
# Fill code/saved_models and code/third_party for the image (run on the build machine, internet on).
#   ART=/work/art bash build/prepare_models.sh
# ART holds the Kaggle outputs of the LB 67.58 run:
#   $ART/dpo_ckpt/{adapter_config.json,adapter_state.pt}      lifemate-qwen35-dpo  lm_q35_dpo/dpo_q35/ckpt-000083
#   $ART/pmask_ckpt/{adapter_config.json,adapter_state.pt}    lifemate-qwen35-pmask  lm_q35_pmask/sft_q35_pmask/ckpt-000494 (lm-B-116 vote)
#   $ART/rename_ckpt/{adapter_config.json,adapter_state.pt}   lifemate-qwen35-rename lm_q35_rename/sft_q35_rename/ckpt-000494 (vote)
#   $ART/whisper_model/*                                       lifemate-qwen35-large lm_q35_large/whisper_large/model
#   $ART/gip/model_best.pt                                     lifemate-gipformer-full gip_full/lr15/model_best.pt
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
ART=${ART:-/work/art}
HF=${HF:-/work/hf}
M=$HERE/code/saved_models
mkdir -p "$M" "$HERE/code/third_party" "$HF"

sha() { sha256sum "$1" | cut -c1-16; }
[ "$(sha $ART/dpo_ckpt/adapter_state.pt)" = 58c1a0b23185e102 ] || { echo "ckpt-000083 khác bản LB 67.58"; exit 1; }

# 1) Qwen3.5-4B base (revision of every Kaggle run), merged with the 107 LoRA in a throw-away container (peft not in the image)
docker run --rm -v "$HF:/hf" -v "$ART:/art:ro" -v "$HERE/build:/build:ro" -v "$M:/out" -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
    -e HF_HOME=/hf lifemate-env bash -c '
  set -e
  uv pip install --python /opt/venv/bin/python -q peft
  BASE=$(/opt/venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s(\"Qwen/Qwen3.5-4B\", revision=\"851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a\"))")
  rm -rf /out/qwen35_4b_lifemate
  CUDA_VISIBLE_DEVICES= /opt/venv/bin/python /build/merge_qwen.py --base "$BASE" --ckpt /art/dpo_ckpt --out /out/qwen35_4b_lifemate
  # Gipformer 1.5 base repo: only bpe.model (tokenizer) is needed next to the fine-tuned weights
  /opt/venv/bin/python -c "from huggingface_hub import hf_hub_download as h; import shutil, os; os.makedirs(\"/out/gipformer15_lifemate\", exist_ok=True); [shutil.copy(h(\"g-group-ai-lab/gipformer1.5-68M-rnnt\", f, revision=\"dd9227dcd8705c13f33bdbe59728d546ab94480f\"), \"/out/gipformer15_lifemate/\" + f) for f in (\"bpe.model\", \"tokens.txt\")]"
'

# 1b) lm-B-116 voters: LoRA 101 and 096 as differences to the merged 107 weights
docker run --rm -v "$ART:/art:ro" -v "$HERE/build:/build:ro" -v "$M:/out" lifemate-env \
    /opt/venv/bin/python /build/make_vote_loras.py --ref /art/dpo_ckpt --ckpt 101=/art/pmask_ckpt --ckpt 096=/art/rename_ckpt --out /out

# 2) ASR weights fine-tuned on train (Kaggle outputs)
rm -rf "$M/phowhisper_large_lifemate"; cp -r "$ART/whisper_model" "$M/phowhisper_large_lifemate"
cp "$ART/gip/model_best.pt" "$M/gipformer15_lifemate/model_best.pt"

# 3) icefall at the commit used for training (Zipformer + beam search code only, symlinks resolved)
ICE_COMMIT=9c966762e058bd7ba79d9da71e42fc06b64b703e
T=$(mktemp -d); curl -sL "https://codeload.github.com/k2-fsa/icefall/tar.gz/$ICE_COMMIT" | tar xz -C "$T"
SRC="$T/icefall-$ICE_COMMIT"; DST="$HERE/code/third_party/icefall"; rm -rf "$DST"
mkdir -p "$DST/egs/librispeech/ASR"
cp -rL "$SRC/icefall" "$DST/icefall"
cp -rL "$SRC/egs/librispeech/ASR/zipformer" "$DST/egs/librispeech/ASR/zipformer"
cp "$SRC/LICENSE" "$DST/LICENSE"; echo "$ICE_COMMIT" > "$DST/COMMIT"
rm -rf "$T"
find "$HERE/code" -name __pycache__ -prune -exec rm -rf {} +
du -sh "$M"/* "$DST"
