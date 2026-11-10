"""LifeMate inference, one sample at a time: audio -> ASR (PhoWhisper-large FT beam5+prompt, Gipformer FT beam4, learned word
fusion) -> Qwen3.5-4B (LoRA merged) step-wise agent -> zaic_tools calls.

Same recipe as the leaderboard run k015 (LB 62.51): Kiet's lmlib agent (guard 015, k=0), rule 035 time normalisation, fusion
model lm-A-054. Differences forced by the docker rules: every sample runs alone with exactly one ToolEnv, so rule 035 is
applied right before each env.call instead of replayed on a fresh session, and Gipformer runs through sherpa-onnx (exported
from the same weights; 198/200 public transcripts identical to the icefall beam-4 cache).

predict.py and predict_notebook.ipynb both call Pipeline.run, so both files hold the same calls.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SEED = 0
MODELS = Path(os.environ.get("LM_MODELS", HERE.parent / "saved_models"))
DEVICE = os.environ.get("LM_DEVICE", "cuda")  # cpu only for local checks without a GPU
# vLLM settings of the k015 public run; gpu_memory_utilization lower so Whisper fits next to it on a 24 GB card
LLM = {"backend": "vllm", "dtype": "half", "max_model_len": 16384, "gpu_memory_utilization": 0.62, "enable_thinking": False,
       "seed": SEED, "enforce_eager": True, "language_model_only": True, "max_num_seqs": 4, "max_num_batched_tokens": 1024,
       "enable_chunked_prefill": True}
# Agent of the k015 public run; budget 25 s of model time instead of 120 s (official limit 30 s per sample)
AGENT = {"max_steps": 8, "max_new_tokens": 256, "max_invalid": 2, "sample_budget_s": 25.0, "result_chars": 1500,
         "block_read_ask": True, "block_xref_ask": True, "read_repeat_feedback": True, "nudge_done_after_read": True,
         "max_guard": 3}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_split(root: Path) -> Path:
    """The split folder under /data (private_test at grading). /data may also be the split folder itself."""
    if (root / f"{root.name}_tools_catalog.json").exists():
        return root
    found = sorted(p for p in root.iterdir() if p.is_dir() and (p / f"{p.name}_tools_catalog.json").exists() and p.name != "train")
    found = [p for p in found if p.name == "private_test"] or found
    if not found:
        raise FileNotFoundError(f"no <split>/<split>_tools_catalog.json under {root}")
    return found[0]


class NormalizingEnv:
    """The sample's only ToolEnv; rule 035 (time arithmetic from the request and observed tool results) edits the arguments
    right before each call, and an edit that fails validation is dropped so the model's own call goes through."""

    def __init__(self, env, row, request, normalize):
        self.env, self.row, self.request, self.normalize = env, row, request, normalize
        self.steps, self.edits = [], 0

    def validate(self, name, args):
        return self.env.validate(name, args)

    def call(self, name, args):
        try:
            fixed, audit = self.normalize(self.row, self.request, self.steps, name, args)
            if audit and not self.env.validate(name, fixed).get("ok"):
                fixed, audit = args, []
        except Exception as e:  # a rule bug must never lose the model's call
            print(f"[rule035] {self.row.get('id')}: {type(e).__name__}: {e}", flush=True)
            fixed, audit = args, []
        result = self.env.call(name, fixed)
        self.edits += len(audit)
        self.steps.append({"kind": "call", "name": name, "arguments": fixed, "result": result, "normalization": audit})
        return result

    def get_tool_calls(self):
        return self.env.get_tool_calls()

    def get_state_hash(self):
        return self.env.get_state_hash()


class Pipeline:
    def __init__(self, data_root="/data", models=MODELS, dry_run=False):
        t0 = time.perf_counter()
        self.dry_run = dry_run or os.environ.get("LM_DRY_RUN") == "1"
        self.split_dir = find_split(Path(data_root))
        self.split = self.split_dir.name
        from lmlib.run import import_zaic

        self.zt = import_zaic(self.split_dir)
        self.catalog_json = json.loads((self.split_dir / f"{self.split}_tools_catalog.json").read_text(encoding="utf-8"))
        self._init_fusion()
        self._init_agent()
        models = Path(models)
        # LLM first: vLLM checks free GPU memory when it starts, Whisper then takes part of the rest
        from lmlib.llm import make_llm

        mock = self.dry_run or os.environ.get("LM_MOCK_LLM") == "1"  # LM_MOCK_LLM: real ASR, stand-in LLM (CPU checks)
        self.llm = make_llm({"backend": "mock", "seed": SEED} if mock else dict(LLM, model=str(models / "qwen35"), revision=None))
        self._init_whisper(models / "whisper")
        self._init_gipformer(models / "gipformer")
        self.load_s = time.perf_counter() - t0
        print(f"[load] split {self.split}, models loaded in {self.load_s:.1f}s", flush=True)

    # ---------------------------------------------------------------- setup
    def _init_fusion(self):
        from asr_fuse import SpanModel, TrigramLM, spoken_text

        saved = json.loads((HERE / "assets/fuse_model.json").read_text(encoding="utf-8"))
        self.fuse_model = SpanModel(saved["weights"], saved["mean"], saved["scale"])
        self.spoken_text = spoken_text
        app_words, catalog_text = {}, []
        for app in self.catalog_json["apps"]:
            own = [app.get("name_vi", ""), app.get("description", "")]
            for tool in app["tools"]:
                own.append(tool.get("description", ""))
                own += [p.get("description", "") for p in (tool.get("parameters") or {}).get("properties", {}).values()]
            own = [t for t in own if t]
            app_words[app["id"]] = {w for t in own for w in spoken_text(t)}
            catalog_text += own
        self.app_words = app_words
        train_texts = json.loads((HERE / "assets/train_texts.json").read_text(encoding="utf-8"))
        self.lm = TrigramLM(train_texts + catalog_text)  # make_fuse_cache.py: train audio_text + this split's catalog

    def _init_agent(self):
        from action_normalizer import normalize_action
        from lmlib.agent import AgentConfig, Catalog

        self.normalize = normalize_action
        self.catalog = Catalog(self.catalog_json)
        self.acfg = AgentConfig(**AGENT)

    def _init_whisper(self, path: Path):
        if self.dry_run:
            self.whisper = None
            return
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        proc = WhisperProcessor.from_pretrained(str(path))
        self.w_tok, self.w_fe = proc.tokenizer, proc.feature_extractor
        self.w_tok.set_prefix_tokens(language="vietnamese", task="transcribe", predict_timestamps=False)
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(str(path), torch_dtype=dtype).to(DEVICE).eval()
        model.generation_config.forced_decoder_ids = None
        model.config.forced_decoder_ids = None
        self.whisper = model

    def _init_gipformer(self, path: Path):
        if self.dry_run:
            self.gip = None
            return
        import sherpa_onnx

        self.gip = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(path / "encoder.onnx"), decoder=str(path / "decoder.onnx"), joiner=str(path / "joiner.onnx"),
            tokens=str(path / "tokens.txt"), num_threads=int(os.environ.get("LM_GIP_THREADS", "8")), sample_rate=16000,
            feature_dim=80, decoding_method="modified_beam_search", max_active_paths=4)

    # ---------------------------------------------------------------- ASR
    def _whisper(self, items: list[dict], variant: str) -> dict:
        from lmlib.whisper_decode import decode_items

        return decode_items(self.whisper, self.w_tok, self.w_fe, items, self.split_dir, variant, DEVICE)

    def _gipformer(self, audios: list[str]) -> dict:
        import numpy as np
        from lmlib.asr import read_wave

        streams = []
        for a in audios:
            s = self.gip.create_stream()
            s.accept_waveform(16000, np.ascontiguousarray(read_wave(self.split_dir / a), dtype=np.float32))
            streams.append(s)
        self.gip.decode_streams(streams)
        return {a: s.result.text.strip() for a, s in zip(audios, streams)}

    def _context_words(self, row) -> set:
        def strings(x, out):
            if isinstance(x, dict):
                for v in x.values():
                    strings(v, out)
            elif isinstance(x, list):
                for v in x:
                    strings(v, out)
            elif isinstance(x, str) and len(x) <= 80:
                out.append(x)
            return out

        texts = strings((row.get("context") or {}).get("user_profile"), [])
        for turn in row.get("history", []):
            if turn.get("role") != "user":
                texts += [turn["text"]] if turn.get("text") else []
                strings(turn.get("tool_results"), texts)
        return {w for t in texts for w in self.spoken_text(t)}

    def transcribe(self, row) -> dict:
        """{audio: fused transcript} for every user audio of the sample (history turns, then the final request)."""
        from asr_fuse import fuse
        from lmlib.data import audio_paths
        from lmlib.whisper_decode import context_prompt

        audios = audio_paths(row)
        if self.dry_run:
            return {a: "" for a in audios}
        history = audios[:-1]
        greedy = self._whisper([{"audio": a, "prompt": ""} for a in history], "greedy") if history else {}
        beam = {}
        for a in audios:  # earlier user turns enter the prompt as their greedy transcript, as in the k103b cache
            beam.update(self._whisper([{"audio": a, "prompt": context_prompt(row, a, greedy)}], "beam5_prompt"))
        for a, t in beam.items():
            if not t.strip():
                beam[a] = greedy.get(a) or self._whisper([{"audio": a, "prompt": ""}], "greedy")[a]
        gip = self._gipformer(audios)
        context = self._context_words(row)
        installed = {w for app in (row.get("context") or {}).get("installed_apps", {}) for w in self.app_words.get(app, ())}
        out = {}
        for a in audios:
            try:
                fused = fuse(beam[a], gip[a], self.lm, context, model=self.fuse_model, app_words=installed)
            except Exception as e:
                print(f"[fuse] {row['id']} {a}: {type(e).__name__}: {e}", flush=True)
                fused = ""
            out[a] = fused if fused.strip() else beam[a]
        return out

    # ---------------------------------------------------------------- one sample
    def rows(self) -> list[dict]:
        with open(self.split_dir / f"{self.split}.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def run(self, row: dict) -> dict:
        """One sample end to end with its single ToolEnv; never raises, a failure keeps the calls made so far."""
        from lmlib.agent import Episode, run_episodes
        from lmlib.run import inference_row

        t1 = time.perf_counter()
        env = self.zt.ToolEnv(self.split, row["id"], root=self.split_dir.parent)
        info = {}
        try:
            t_asr = time.perf_counter()
            texts = self.transcribe(row)
            asr_s = time.perf_counter() - t_asr
            request = texts.get(row["audio"], "")
            irow = inference_row(row, "public")
            wrapped = NormalizingEnv(env, irow, request, self.normalize)
            ep = Episode(irow, request, wrapped, time.time(), asr_s=asr_s)
            run_episodes([ep], self.llm, self.catalog, texts, self.acfg)
            info = {"request": request, "finished": ep.finished, "asr_s": round(asr_s, 2), "llm_s": round(ep.llm_s, 2),
                    "steps": sum(s.get("kind") == "call" for s in ep.steps), "rule035_edits": wrapped.edits}
        except Exception as e:
            print(f"[run] {row['id']}: {type(e).__name__}: {e}", flush=True)
            info = {"error": f"{type(e).__name__}: {e}"}
        ms = int((time.perf_counter() - t1) * 1000)
        return {"id": row["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash(), "time": ms, "info": info}
