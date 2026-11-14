"""LifeMate inference, one sample at a time: ASR (Whisper beam5_prompt + Gipformer beam 4) -> one transcript string
(dualtext) -> agent loop on Qwen3.5-4B + LoRA (SFT 096 + DPO 107, merged) -> tool calls go through the sample's single
ToolEnv. Each step the merged 107 model and two LoRAs on top of it (101 and 096, stored as differences to 107) answer, and
the call with most votes runs, ties keep 107 (lm-B-116, LB 68.52). The time rule of lm-B-035 (action_normalizer) is
applied to each proposal right before env.validate / env.call, so there is exactly one ToolEnv per sample (the Kaggle run
applied it in a second replay session).

Used by predict.py and predict_notebook.ipynb; every default lives in DEFAULTS.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
MODELS = CODE / "saved_models"
# vLLM forks its engine when CUDA is not yet up in this process (the Jupyter kernel); torch then hangs moving Whisper to
# the GPU. predict.py already got spawn because CUDA was initialised first.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

DEFAULTS = {
    "seed": 42,
    "llm": {"backend": "vllm", "model": str(MODELS / "qwen35_4b_lifemate"), "revision": None, "dtype": "half",
            # 0.50: vLLM + LoRA takes ~1.6 GiB above its share and Whisper beam x3 peaks at ~7.8 GiB; 0.60 ran out of memory
            # on 24 GB (lm-D-121). The KV cache left (~2 GiB) still holds several 16k-token prompts.
            "max_model_len": 16384, "gpu_memory_utilization": 0.50, "enable_thinking": False, "seed": 0,
            # CUDA graphs for decode only, no torch.compile; whole prompt in one prefill step. Same outputs as the eager
            # 1024-token-chunk setting on 20 public cases, LLM time 4.5 -> 1.8 s per case on an RTX 3090 (lm-D-119)
            "enforce_eager": False, "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
            "language_model_only": True, "max_num_seqs": 4, "max_num_batched_tokens": 16384, "enable_chunked_prefill": True,
            "prompt_token_ids": True,  # vLLM gets the ids counted for the length check, no second tokenisation
            # lm-B-116 voters on top of the merged 107 weights (build/make_vote_loras.py)
            "loras": [str(MODELS / "lora_101_minus_107"), str(MODELS / "lora_096_minus_107")], "max_lora_rank": 32},
    # agent of lm-sft-096 / 107; budget = wall clock of the sample from before its audio is read (limit 30 s)
    "agent": {"max_steps": 8, "max_new_tokens": 256, "max_invalid": 2, "sample_budget_s": 24.0, "budget_mode": "wall",
              "result_chars": 1500, "block_read_ask": True, "block_xref_ask": True, "read_repeat_feedback": True,
              "nudge_done_after_read": True, "max_guard": 3, "vote_loras": True},
    "asr_beam_last": None,  # Whisper beam5_prompt for the final audio + N latest history audios; None = every audio
    "asr_reuse_encoder": False,  # one Whisper encoder pass per audio shared by greedy + beam
    "asr_expandable_segments": True,  # PyTorch allocator setting for the ASR process (lm-D-121: VRAM peak on 13-audio samples)
    "asr_beam_workers": 3,  # threads running the per-audio Whisper beam5_prompt decodes at once (lm-D-119: same text, ASR -18%)
    "whisper_dir": str(MODELS / "phowhisper_large_lifemate"),
    "gipformer_dir": str(MODELS / "gipformer15_lifemate"),
    "icefall_dir": str(CODE / "third_party" / "icefall"),
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_split(root: Path = Path("/data")) -> Path:
    """The split folder under /data that holds <split>_tools_catalog.json (private_test at grading time)."""
    hits = sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / f"{p.name}_tools_catalog.json").exists())
    if not hits:
        raise FileNotFoundError(f"no <split>/<split>_tools_catalog.json under {root}")
    return hits[0]


def load_cases(split_dir: Path) -> list[dict]:
    with open(split_dir / f"{split_dir.name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def import_tool_env(split_dir: Path):
    """ToolEnv from the split's own zaic_tools (never a copy shipped in the image)."""
    sys.path.insert(0, str(split_dir))
    for m in [m for m in sys.modules if m == "zaic_tools" or m.startswith("zaic_tools.")]:
        del sys.modules[m]
    from zaic_tools import ToolEnv

    return ToolEnv


class NormalizedEnv:
    """The sample's ToolEnv; each proposal goes through the lm-B-035 time rule before validate / call."""

    def __init__(self, env, row: dict, request: str):
        from lifemate.action_normalizer import normalize_action

        self.env, self.row, self.request, self.steps, self._norm = env, row, request, [], normalize_action

    def _args(self, name, args):
        return self._norm(self.row, self.request, self.steps, name, args or {})[0]

    def validate(self, name, args):
        return self.env.validate(name, self._args(name, args))

    def call(self, name, args):
        fixed = self._args(name, args)
        result = self.env.call(name, fixed)
        self.steps.append({"kind": "call", "name": name, "arguments": fixed, "result": result})
        return result

    def __getattr__(self, item):
        return getattr(self.env, item)


class LifeMatePipeline:
    def __init__(self, split_dir: Path, cfg: dict | None = None):
        from lmlib.agent import AgentConfig, Catalog
        from lmlib.llm import make_llm
        from lifemate.asr_engine import ASREngine

        self.cfg = json.loads(json.dumps(cfg or DEFAULTS))
        self.split_dir = Path(split_dir)
        catalog = json.loads((self.split_dir / f"{self.split_dir.name}_tools_catalog.json").read_text(encoding="utf-8"))
        self.catalog = Catalog(catalog)
        self.acfg = AgentConfig(**self.cfg["agent"])
        t = time.time()
        self.llm = make_llm(self.cfg["llm"])  # vLLM first: it reserves its share of the GPU
        if self.cfg.get("asr_expandable_segments"):
            import torch

            # this process only (the vLLM engine runs in its own): less fragmentation in the parallel Whisper beams
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        self.asr = ASREngine(self.cfg["whisper_dir"], self.cfg["gipformer_dir"], self.cfg["icefall_dir"],
                             beam_last=self.cfg.get("asr_beam_last"), reuse_encoder=self.cfg.get("asr_reuse_encoder", False),
                             beam_workers=self.cfg.get("asr_beam_workers", 1))
        self.load_s = time.time() - t
        self.warmup()

    def warmup(self) -> None:
        """One short generation so the first test case does not pay for kernel compilation (LoRA kernels included)."""
        conv = [[{"role": "user", "content": "Trả về {\"done\": true}"}]]
        if self.acfg.vote_loras:
            self.llm.generate_loras(conv, 8)
        else:
            self.llm.generate(conv, 8)

    def predict(self, row: dict, env) -> dict:
        """Runs ASR + agent for one sample on its ToolEnv; returns the trace (tool calls / hash are read from env)."""
        from lmlib.agent import Episode, run_episodes
        from lmlib.dualtext import dual

        t0 = time.time()
        asr = self.asr.transcribe_row(row, self.split_dir)
        texts = {a: dual(v["whisper"], v["gip"]) for a, v in asr.items()}
        asr_s = time.time() - t0
        request = texts[row["audio"]]
        clean = {k: v for k, v in row.items() if k not in ("label", "audio_text")}
        clean["history"] = [{k: v for k, v in t.items() if k != "audio_text"} for t in row.get("history", [])]
        ep = Episode(clean, request, NormalizedEnv(env, clean, request), t0, asr_s=asr_s)
        run_episodes([ep], self.llm, self.catalog, texts, self.acfg)
        return {"request": request, "finished": ep.finished, "asr_s": round(asr_s, 3), "llm_s": round(ep.llm_s, 3),
                "steps": len(ep.steps), "transcripts": texts}
