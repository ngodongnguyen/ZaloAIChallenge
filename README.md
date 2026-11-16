<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&amp;color=0:0068FF,100:7C3AED&amp;height=140&amp;section=header&amp;text=SOH_12A7&amp;fontSize=38&amp;fontColor=FFFFFF" alt="SOH_12A7 — Zalo AI Challenge 2026" width="100%" />
</p>

# Zalo AI Challenge 2026 — SOH_12A7

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Zalo AI Challenge 2026](https://img.shields.io/badge/Zalo_AI_Challenge-2026-0068FF?style=flat-square)](#zalo-ai-challenge-2026--soh_12a7)
[![Track 1: LifeMate](https://img.shields.io/badge/Track_1-LifeMate-00B8D9?style=flat-square)](#pipeline)
[![Public LB: 68.52](https://img.shields.io/badge/Public_LB-68.52-brightgreen?style=flat-square)](#results-and-runtime)
[![Docker LB: 68.44](https://img.shields.io/badge/Docker_LB-68.44-blue?style=flat-square)](#results-and-runtime)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Checkpoints-FFD21E?style=flat-square)](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final)
[![Offline inference](https://img.shields.io/badge/Inference-Offline-5C2D91?style=flat-square)](#run-offline)

<p align="center">
  <a href="https://github.com/ngodongnguyen/ZaloAIChallenge">
    <img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&amp;pause=1400&amp;color=0068FF&amp;center=true&amp;vCenter=true&amp;width=700&amp;lines=LifeMate+%7C+Vietnamese+Voice+Agent;Listen+%E2%86%92+Plan+%E2%86%92+Call+Tools;SOH_12A7+%7C+Zalo+AI+Challenge+2026" alt="LifeMate — Vietnamese voice agent by SOH_12A7" />
  </a>
</p>

<p align="center">
  <img src="assets/lifemate-track-overview.png" alt="Zalo AI Challenge 2026 — Track 1: LifeMate" width="720" />
</p>

Vietnamese speech to executable tool calls for **Track 1: LifeMate**. The submission combines two fine-tuned speech recognizers with a Qwen3.5-4B agent, then executes the selected actions through the organizer's simulator. Inference runs offline on one GPU.

This repository also contains DataMate experiments and separate team-member pipelines. The solution described below is the LifeMate submission under [`kiet/notebook-kaggle/lifemate/docker-submit/`](kiet/notebook-kaggle/lifemate/docker-submit/).

**Public leaderboard:** 68.52 for the Kaggle voting run; **68.44 for its Docker output**. These are recorded public scores, not private-test results. The packaged models total approximately **5.94B parameters**.

[Pipeline](#pipeline) · [Checkpoints](#released-checkpoints-on-hugging-face) · [Results and runtime](#results-and-runtime) · [Run offline](#run-offline) · [Reproduce training](#reproduce-training) · [Repository guide](#repository-guide)

## 🛠 Tech Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,pytorch,docker,git,linux" alt="Python, PyTorch, Docker, Git and Linux" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Serving-vLLM-7C3AED?style=flat-square" alt="vLLM serving" />
  <img src="https://img.shields.io/badge/Training-SFT_%2B_DPO-0068FF?style=flat-square" alt="SFT and DPO training" />
  <img src="https://img.shields.io/badge/Ensemble-LoRA_Voting-00B8D9?style=flat-square" alt="Step-level LoRA voting" />
</p>

## Pipeline

```text
Current request audio + audio from conversation history
    │
    ├── PhoWhisper-large, fine-tuned with LoRA and merged
    └── Gipformer 1.5, fine-tuned Zipformer RNN-T
              │
              ▼
    Whisper transcript + Gipformer disagreement hints
              │
              ▼
    Qwen3.5-4B: SFT → DPO, merged weights
      + two SFT LoRA variants voting at each agent step
              │
              ▼
    Normalize time arguments → validate → execute
              │
              ▼
    One ToolEnv per request → submission.jsonl
```

**Speech recognition.** PhoWhisper-large uses beam search with profile names, names from tool results and earlier transcripts as context. Gipformer uses modified beam search. Whisper supplies the primary text; differing Gipformer spans are appended as `[ASR 2: …]`, allowing the agent to resolve ambiguity from context.

**Agent decisions.** The prompt includes the available tool catalog, user profile, conversation history and results of earlier calls. Each of at most eight steps produces one JSON action: a tool call, `sys.ask_missing_info`, or `{"done": true}`. The merged DPO model and two SFT variants propose actions on the same prompt. Voting compares tool names and normalized arguments; ties keep the merged model's proposal. Only the selected action is executed.

**Execution.** A fixed normalizer adjusts time arguments using the request and previously observed tool results. Calls pass through `env.validate` before `env.call`. All voters share the sample's single `ToolEnv`; the pipeline does not inspect environment files directly. A 24-second agent budget leaves room within the 30-second sample limit, but is checked between steps rather than acting as a hard process timeout.

Implementation: [`lifemate/pipeline.py`](kiet/notebook-kaggle/lifemate/docker-submit/code/lifemate/pipeline.py), [`lifemate/asr_engine.py`](kiet/notebook-kaggle/lifemate/docker-submit/code/lifemate/asr_engine.py), [`lmlib/agent.py`](kiet/notebook-kaggle/lifemate/docker-submit/code/lmlib/agent.py).

## Models and serving

| Component | Base model | Adaptation | Parameters in package |
| :--- | :--- | :--- | ---: |
| Primary ASR | `vinai/PhoWhisper-large` | LoRA r32/α64 on 5,036 training audios, merged | 1.543B |
| Auxiliary ASR | Gipformer 1.5, Zipformer RNN-T | Continued training on the training audios | 0.070B |
| Agent | `Qwen/Qwen3.5-4B`, language component | LoRA r16 SFT followed by DPO, merged; vision and MTP removed | 4.206B |
| Two voting adapters | SFT variants 096 and 101 | Differences relative to merged model 107, stored at rank 32 | 0.122B |
| **Total, rounded** | | | **5.94B** |

The two adapters reuse one language model rather than loading three full models. Their delta representation reconstructs the corresponding SFT variants on top of the merged DPO weights.

The submission uses **vLLM 0.32.0**, FP16, non-thinking generation, greedy decoding and a 16,384-token inference context. Training uses a maximum sequence length of 8,192. Seeds and runtime defaults are defined in [`pipeline.py`](kiet/notebook-kaggle/lifemate/docker-submit/code/lifemate/pipeline.py); exact base revisions and training seeds are listed in the [training guide](kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/README.md).

## Released checkpoints on Hugging Face

Our fine-tuned checkpoints are published in [SOH_12A7 LifeMate models](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final). The links below select the frozen `final` release.

| Checkpoint | Download / browse | Role |
| :--- | :--- | :--- |
| PhoWhisper-large fine-tuned | [whisper_large_lifemate](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/whisper_large_lifemate) | Primary ASR, merged weights and tokenizer |
| Gipformer 1.5 fine-tuned | [gipformer15_lifemate](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/gipformer15_lifemate) | Auxiliary ASR checkpoint |
| Qwen SFT 046 | [sft046_ckpt-000610](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/lora/sft046_ckpt-000610) | Initial SFT adapter, warm start for subsequent training |
| Qwen SFT 096 | [sft096_rename_ckpt-000494](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/lora/sft096_rename_ckpt-000494) | App/tool-renaming variant and voting member |
| Qwen SFT 101 | [sft101_pmask_ckpt-000494](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/lora/sft101_pmask_ckpt-000494) | Parameter-renaming variant and voting member |
| Qwen DPO 107 | [dpo107_ckpt-000083](https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models/tree/final/lora/dpo107_ckpt-000083) | Adapter merged into the submission's primary LLM |

**Pinned model commit:** `ca31d098477c0ea130ab79852e88ccaf3ccf9110`.

The Qwen downloads are training adapters (`adapter_state.pt` and `adapter_config.json`), not standalone merged language models. Follow the [merge and voting-adapter instructions](kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/README.md) to reconstruct the inference package.

**Training intermediates:** [SOH_12A7 LifeMate data](https://huggingface.co/datasets/kietnehi1211/zac2026-soh12a7-lifemate-data/tree/final), pinned commit `e55bfaef35b9587e6ed828c817c9a60d49f6d47e`. This separate dataset contains TRAIN-derived transcripts and DPO pairs for reproduction.

## Results and runtime

| Artifact | Public leaderboard | Evidence |
| :--- | ---: | :--- |
| Step-level LoRA voting, Kaggle run `lm-B-116` | **68.52** | Recorded leaderboard submission |
| Docker voting output, run `lm-D-121` | **68.44** | Recorded leaderboard submission of Docker predictions |

The final packaged image was also tested on all **634 public samples** on an **RTX 3090 24 GB**:

| Measurement | Final image run |
| :--- | ---: |
| Mean sample time, including ASR | 8.1 s |
| p99 sample time | 17.4 s |
| Slowest sample | 22.3 s |
| Execution errors | 0 |
| Peak GPU memory | 22.6 GB |
| Final-state hashes matching the Kaggle voting run | 632 / 634 |

These are historical measurements recorded in the [experiment log](kiet/.vscode/history_plan/lifemate.md), not a fresh benchmark. The 68.44 leaderboard file and the final image verification run are separate artifacts; no new leaderboard score is inferred for the latter. Model loading is measured separately from sample inference.

The target grading hardware is **one NVIDIA A30 24 GB, 16 CPU cores and 64 GB RAM**. The RTX 3090 measurements are a proxy; they do not establish A30 latency. Fixed seeds and greedy generation also do not guarantee identical outputs across hardware or serving configurations.

## Run offline

Use Linux with Docker, NVIDIA Container Toolkit and a compatible NVIDIA driver. The submission image uses CUDA 13.2 and must already contain the fine-tuned models, tokenizers and required third-party code. A source checkout alone does not contain the model weights.

Given the prepared image `zac2026-soh_12a7:v1`, mount a parent directory containing the organizer's split:

```text
/path/to/test-data/
└── private_test/
    ├── private_test.jsonl
    ├── private_test_tools_catalog.json
    ├── audio/
    ├── zaic_tools/
    └── ... organizer-provided split files
```

The split is discovered through `<split>/<split>_tools_catalog.json`. Its own `zaic_tools` package is imported from the read-only data mount.

```bash
mkdir -p result

docker run --rm --gpus all --network none \
  -v /path/to/test-data:/data:ro \
  -v "$PWD/result:/result" \
  zac2026-soh_12a7:v1 bash /code/predict.sh
```

Output: `result/submission.jsonl`. Each line contains `id`, `tool_calls`, `state_hash` and `time` in milliseconds. Timing includes the sample's ASR and agent execution; model loading is printed separately to stdout.

For the notebook entry point, start the same image with local access to Jupyter:

```bash
docker run --rm --gpus all \
  -p 127.0.0.1:9777:9777 \
  -v /path/to/test-data:/data:ro \
  -v "$PWD/result:/result" \
  zac2026-soh_12a7:v1 bash /code/start_jupyter.sh
```

Open `http://localhost:9777`, use token `zac2026`, and Run All in `/code/predict_notebook.ipynb`. This entry point writes `result/jupyter_submission.jsonl` through the shared inference pipeline. Jupyter needs only the published local port for browser access; inference uses the bundled artifacts and requires no Internet connection. The CLI command above additionally disables the container network.

For image preparation and packaging, follow the [Docker runbook](kiet/DOCKER_RUNBOOK_LIFEMATE.md) and the submission [Dockerfile](kiet/notebook-kaggle/lifemate/docker-submit/Dockerfile). Use that directory as the build context; the root Dockerfile belongs to a separate pipeline. Model preparation requires the checkpoint layout expected by [`build/prepare_models.sh`](kiet/notebook-kaggle/lifemate/docker-submit/build/prepare_models.sh).

## Reproduce training

The [complete training guide](kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/README.md) contains the numbered notebooks and scripts, input/output dependencies, hyperparameters, seeds, artifact checksums and download URLs. It is the reference for reproducing the submitted weights.

| Phase | Method | Result |
| :--- | :--- | :--- |
| ASR adaptation | Fine-tune PhoWhisper-large and Gipformer on organizer TRAIN audio | Two adapted recognizers |
| Out-of-fold transcription | Train Gipformer in five folds and transcribe held-out audio; construct the noisy transcript cache | Realistic ASR errors for LLM training |
| Initial SFT | Replay labeled TRAIN trajectories; supervise the next JSON decision at each step | Initial Qwen adapter 046 |
| Robustness SFT | Add history decisions, shuffle/drop catalog apps, shuffle tool results, rename apps/tools; train a parameter-renaming variant | SFT adapters 096 and 101 |
| Preference training | Generate candidate decisions on TRAIN prompts; pair gold decisions with wrong sampled calls | 1,321 DPO pairs; model 107 |
| Packaging | Merge model 107; express 096 and 101 as delta adapters for step-level voting | Offline inference weights |

The release recipe uses **1,545 TRAIN samples and 5,036 audio files**. Its examples come from organizer labels, simulator replay, transcript noise and augmentation; the recipe does not use externally generated LLM/API examples. Other synthetic-data experiments in this repository are separate from this release recipe.

Training notebooks target **Kaggle, 2× T4 16 GB, Internet On**, with inputs under `/kaggle/input/...`. Some LLM stages require two sessions with checkpoint resume. Follow the guide's dependency order; the voting-adapter step needs the SFT variants and the DPO checkpoint before model preparation can finish.

The guide links the released **training data** and **model artifacts**, with the `final` tag and recorded commit IDs. The organizer's original dataset is obtained separately through the competition's authorized access. Use the pinned artifacts and validate the listed checksums when reproducing a stage.

## Repository guide

| Path | Purpose |
| :--- | :--- |
| [`kiet/notebook-kaggle/lifemate/docker-submit/code/`](kiet/notebook-kaggle/lifemate/docker-submit/code/) | Submission inference, notebook entry point and solution README |
| [`…/code/training_code/`](kiet/notebook-kaggle/lifemate/docker-submit/code/training_code/) | Numbered reproduction notebooks and scripts |
| [`…/docker-submit/build/`](kiet/notebook-kaggle/lifemate/docker-submit/build/) | Merge adapters and prepare packaged models |
| [`kiet/notebook-kaggle/lifemate/`](kiet/notebook-kaggle/lifemate/) | LifeMate ASR, SFT, DPO, voting and ablation experiments |
| [`kiet/notebook-kaggle/datamate/`](kiet/notebook-kaggle/datamate/) | Track 2: DataMate experiments |
| [`kiet/.vscode/history_plan/lifemate.md`](kiet/.vscode/history_plan/lifemate.md) | Run history, leaderboard records and runtime ablations |
| [`khai/`](khai/) and root `src/`, `train/`, `scripts/` | Separate LifeMate implementation; do not mix its configuration with the submission above |
| [`docs/`](docs/) | Notes and experiment records for the root pipeline |

## Data and execution boundaries

- Training and augmentation use organizer TRAIN data. Public/private test content is excluded from the release's training and data-generation stages.
- Each sample uses exactly one `ToolEnv`. State changes occur through tool calls; environment files are not read directly by the agent.
- Inference uses local fine-tuned weights and makes no external API calls. Base models are used during preparation and are not separately bundled in the final image.
- Competition data remains subject to the organizer's access and usage terms. Access to this source repository does not grant permission to redistribute the data.

## References

The solution builds on PhoWhisper, Gipformer/icefall, Qwen3.5 and vLLM; model revisions are recorded in the training guide. README organization was informed by [Datyth/Lifemate-Challenge](https://github.com/Datyth/Lifemate-Challenge). The architecture, results and reproduction instructions here describe SOH_12A7's own submission.


## License

Original source code and documentation contributed by SOH_12A7 are available under the [MIT License](LICENSE).

Model weights and adapters, datasets, competition materials, images and third-party code retain their respective licenses and usage terms. The MIT license does not relicense these assets; check their original notices and model/dataset cards before reuse.


## 🔗 Các tác giả & Tài khoản GitHub

| | | |
| :---: | :---: | :---: |
| <a href="https://github.com/ngodongnguyen"><img src="https://github.com/ngodongnguyen.png" width="80" alt="Ngô Đông Nguyên" /></a> | <a href="https://github.com/Kietnehi"><img src="https://github.com/Kietnehi.png" width="80" alt="Trương Phú Kiệt" /></a> | <a href="https://github.com/lekhai0123"><img src="https://github.com/lekhai0123.png" width="80" alt="Lê Thanh Khải" /></a> |
| <b><a href="https://github.com/ngodongnguyen">Ngô Đông Nguyên</a></b><br /><a href="https://github.com/ngodongnguyen">@ngodongnguyen</a> | <b><a href="https://github.com/Kietnehi">Trương Phú Kiệt</a></b><br /><a href="https://github.com/Kietnehi">@Kietnehi</a> | <b><a href="https://github.com/lekhai0123">Lê Thanh Khải</a></b><br /><a href="https://github.com/lekhai0123">@lekhai0123</a> |
| <a href="https://github.com/ngodongnguyen"><img src="https://github-readme-stats.vercel.app/api?username=ngodongnguyen&amp;show_icons=true&amp;hide_title=true&amp;hide=issues,contribs,prs&amp;rank_icon=github&amp;hide_border=true" width="260" alt="GitHub stats: ngodongnguyen" /></a> | <a href="https://github.com/Kietnehi"><img src="https://github-readme-stats.vercel.app/api?username=Kietnehi&amp;show_icons=true&amp;hide_title=true&amp;hide=issues,contribs,prs&amp;rank_icon=github&amp;hide_border=true" width="260" alt="GitHub stats: Kietnehi" /></a> | <a href="https://github.com/lekhai0123"><img src="https://github-readme-stats.vercel.app/api?username=lekhai0123&amp;show_icons=true&amp;hide_title=true&amp;hide=issues,contribs,prs&amp;rank_icon=github&amp;hide_border=true" width="260" alt="GitHub stats: lekhai0123" /></a> |
| <img src="https://img.shields.io/github/followers/ngodongnguyen?style=flat-square&amp;label=Followers" alt="ngodongnguyen followers" /><br /><a href="https://github.com/ngodongnguyen"><img src="https://img.shields.io/badge/Profile-GitHub-181717?style=flat-square&amp;logo=github" alt="GitHub profile: ngodongnguyen" /></a> | <img src="https://img.shields.io/github/followers/Kietnehi?style=flat-square&amp;label=Followers" alt="Kietnehi followers" /><br /><a href="https://github.com/Kietnehi"><img src="https://img.shields.io/badge/Profile-GitHub-181717?style=flat-square&amp;logo=github" alt="GitHub profile: Kietnehi" /></a> | <img src="https://img.shields.io/github/followers/lekhai0123?style=flat-square&amp;label=Followers" alt="lekhai0123 followers" /><br /><a href="https://github.com/lekhai0123"><img src="https://img.shields.io/badge/Profile-GitHub-181717?style=flat-square&amp;logo=github" alt="GitHub profile: lekhai0123" /></a> |

## ⭐ Theo dõi dự án

<p align="center">
  <a href="https://github.com/ngodongnguyen/ZaloAIChallenge/stargazers"><img src="https://img.shields.io/github/stars/ngodongnguyen/ZaloAIChallenge?style=for-the-badge&amp;color=yellow" alt="Repository stars" /></a>
  <a href="https://github.com/ngodongnguyen/ZaloAIChallenge/forks"><img src="https://img.shields.io/github/forks/ngodongnguyen/ZaloAIChallenge?style=for-the-badge&amp;color=orange" alt="Repository forks" /></a>
  <a href="https://github.com/ngodongnguyen/ZaloAIChallenge/issues"><img src="https://img.shields.io/github/issues/ngodongnguyen/ZaloAIChallenge?style=for-the-badge&amp;color=red" alt="Open issues" /></a>
</p>

<p align="center">
  <i>Thank you for exploring LifeMate. Give the repository a ⭐ if you find it useful.</i>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&amp;color=0:0068FF,100:7C3AED&amp;height=90&amp;section=footer" alt="LifeMate footer" width="100%" />
</p>
