# ZaloAIChallenge – LifeMate (Team SOH_12A7)

Vietnamese voice assistant that turns spoken requests into tool calls. Zalo AI Challenge 2026, Track 1 (LifeMate).
Each sample goes through **ASR → LLM agent → tool calls on the sample's `ToolEnv`**, fully offline on one GPU.

## Pipeline

```
audio (current turn + history turns)
  ├─ PhoWhisper-large (LoRA fine-tuned, beam 5, prompted with profile names and tool results)
  └─ Gipformer (fine-tuned Zipformer RNN-T, modified beam search)
        └─ merged into one text: Whisper is primary, Gipformer's disagreements are appended as `[ASR 2: …]`
  → Qwen3.5-4B agent (LoRA SFT + DPO, merged), at most 8 steps, one JSON action per step
        (tool call | sys.ask_missing_info | done), 3-way vote between the merged model and 2 LoRA variants
  → time-argument normalizer (fixed rules, no learning)
  → env.validate → env.call on a single ToolEnv per sample
  → submission.jsonl  {id, tool_calls, state_hash, time}
```

| Component | Base model | Fine-tuning | Params |
|---|---|---|---:|
| ASR 1 | `vinai/PhoWhisper-large` | LoRA r32 on the 5036 train audios, merged | 1.543B |
| ASR 2 | Gipformer (Zipformer RNN-T, icefall) | continued training on the train audios | 0.070B |
| LLM | `Qwen/Qwen3.5-4B` (language part only) | LoRA r16: SFT then DPO, merged | 4.206B |
| Vote LoRAs | two LoRA variants of the LLM | SFT variants, stored as deltas, rank 32 | 0.122B |
| **Total** | | | **5.94B** (< 6B) |

## What made the difference
- **Training transcripts with real ASR errors.** Gipformer is trained in 5 folds and transcribes audio it has not seen, so the LLM learns on text that looks like inference-time text.
- **Step-level SFT.** Every step of a gold trajectory is one example (inference-style prompt plus real simulator tool results, target is the next JSON call), with history turns added and catalog augmentation (shuffled or dropped apps, shuffled tool results, renamed apps and tools in 30% of samples).
- **DPO on the model's own mistakes.** 1321 pairs, the gold call is chosen and a wrong sampled call is rejected.

## Repository layout
| Path | Content |
|---|---|
| `kiet/notebook-kaggle/lifemate/` | LifeMate experiments, one folder per Kaggle notebook (ASR fine-tuning, SFT, DPO, voting, ablations) |
| `kiet/notebook-kaggle/lifemate/docker-submit/` | Final Docker submission: `code/` (`predict.sh`, `predict.py`, `predict_notebook.ipynb`, `start_jupyter.sh`, `lifemate/`, `lmlib/`, `training_code/`), `build/`, `vast/` (GPU rental and setup scripts) |
| `kiet/notebook-kaggle/datamate/` | Track 2 (DataMate) experiments |
| `kiet/synthetic-data-llm-generate/`, `kiet/synthetic-data-tts/` | Synthetic data generation (LLM-written samples, TTS audio) |
| `kiet/DOCKER_RUNBOOK_LIFEMATE.md` | Build → submit → private-test runbook |
| `kiet/question-zaic-2026/` | Official organizer FAQ |
| `khai/` | Another member's LifeMate pipeline (Gipformer ASR + Qwen3.5-4B, offline Docker) |
| `docs/` | Competition notes and experiment logs of the `khai/` pipeline |
| `src/`, `train/`, `scripts/` | Code of the `khai/` pipeline |

## Run the submission
```bash
bash /code/predict.sh                       # reads /data/<split>, writes /result/submission.jsonl
bash /code/start_jupyter.sh                 # port 9777, then run predict_notebook.ipynb → /result/jupyter_submission.jsonl
```
In the container, the organizers mount the split under `/data/<split>:ro` and `zaic_tools` is imported from there.

## Training
Order of runs, data and download URLs are in
[`kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/README.md`](kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/README.md).
Notebooks are meant for Kaggle (2× T4, Internet On) and read inputs from `/kaggle/input/...`.

## Rules we follow
- Only the organizers' train set is used for training. Public test questions, audio, catalogs, states and simulators are never used to train, generate data or write rules.
- Single `ToolEnv` per sample, no direct reading of `<split>_environment/`, only tool calls.
- Open-source models released before 2026-10-26 with commercial-friendly licenses; total parameters under 6B.
- Offline inference, greedy decoding, fixed seeds; 30 s per sample including ASR.
- The Docker image contains fine-tuned weights only, never the base models.
- This repo holds competition data and must stay private.
