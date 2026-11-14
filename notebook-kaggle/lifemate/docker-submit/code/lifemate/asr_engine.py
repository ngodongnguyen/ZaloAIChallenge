"""Two ASR passes per sample, the same recipes as the transcripts behind LB 67.58 (lm-sft-107):

* Whisper: PhoWhisper-large fine-tuned on train (lm-A-053, LoRA merged), fp16 + autocast.
  Earlier user turns are first decoded greedy; every audio of the sample is then decoded with `beam5_prompt`
  (5 beams, prompt = profile name + tool-result names + earlier turns, lmlib.whisper_decode.context_prompt).
  An empty beam output keeps the greedy text.
* Gipformer 1.5 (Zipformer RNN-T, icefall) fine-tuned on train (lm-A-059), modified beam search beam 4, fp16 autocast.

Both texts are merged by lmlib.dualtext.dual ("[ASR 2: ...]" when Gipformer hears other words).
Speed, same outputs: Gipformer runs in a thread while Whisper decodes (same CUDA stream: k2's beam search is not
stream-aware, a second stream corrupted it), and each audio's Whisper
log-mel is computed once (the feature extractor works per waveform, so batching does not change it).
Only the sample's own audio and its context/history are used; no file outside the sample is read.
"""
from __future__ import annotations

import sys
from pathlib import Path


class ASREngine:
    def __init__(self, whisper_dir: str, gip_dir: str, icefall_dir: str, device: str = "cuda", beam_last: int | None = None,
                 reuse_encoder: bool = False, beam_workers: int = 1):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.torch, self.device = torch, device
        self.beam_last = beam_last  # beam5_prompt only for the final audio + this many latest history audios (None: all)
        self.reuse_encoder = reuse_encoder  # run the Whisper encoder once per audio (bs 1) for both the greedy and beam passes
        self.beam_workers = beam_workers  # beam5_prompt decodes (independent, bs 1 each) run in this many threads at once
        proc = WhisperProcessor.from_pretrained(whisper_dir)
        self.tok, self.fe = proc.tokenizer, proc.feature_extractor
        self.tok.set_prefix_tokens(language="vietnamese", task="transcribe", predict_timestamps=False)
        self.whisper = WhisperForConditionalGeneration.from_pretrained(whisper_dir, torch_dtype=torch.float16).to(device).eval()
        self.whisper.generation_config.forced_decoder_ids = None
        self.whisper.config.forced_decoder_ids = None

        ice = Path(icefall_dir)
        for p in (str(ice / "egs/librispeech/ASR/zipformer"), str(ice), str(Path(__file__).parent)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import sentencepiece as spm
        import gipft
        from beam_search import modified_beam_search

        self.gipft, self._mbs = gipft, modified_beam_search
        gdir = Path(gip_dir)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(gdir / "bpe.model"))
        self.gip = gipft.build_model(self.sp.get_piece_size(), self.sp.piece_to_id("<blk>"))
        state = torch.load(gdir / "model_best.pt", map_location="cpu", weights_only=False)
        self.gip.load_state_dict(state.get("model", state), strict=True)
        self.gip.to(device).eval()
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(max_workers=1)
        self._beam_pool = ThreadPoolExecutor(max_workers=beam_workers) if beam_workers > 1 else None

    # ------------------------------------------------------------------ Whisper
    def _feats(self, audios: list[str], root: Path) -> dict:
        from lmlib.asr import read_wave

        return {a: self.fe([read_wave(root / a)], sampling_rate=16000, return_tensors="pt").input_features for a in audios}

    def _encode(self, feats: dict) -> dict:
        torch = self.torch
        enc = self.whisper.get_encoder()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            return {a: enc(x.to(self.device)).last_hidden_state for a, x in feats.items()}

    def _whisper(self, items: list[dict], feats: dict, variant: str, encoded: dict | None = None) -> dict[str, str]:
        """lmlib.whisper_decode.decode_items on precomputed log-mels (or encoder outputs)."""
        from transformers.modeling_outputs import BaseModelOutput
        from lmlib.whisper_decode import MAX_NEW_TOKENS, VARIANTS, prompt_ids, strip_to_answer

        torch, v = self.torch, VARIANTS[variant]
        sot = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        out = {}
        for b in range(0, len(items), v["bs"]):
            chunk = items[b : b + v["bs"]]
            if encoded is not None:
                kw = {"encoder_outputs": BaseModelOutput(last_hidden_state=torch.cat([encoded[it["audio"]] for it in chunk]))}
            else:
                kw = {"input_features": torch.cat([feats[it["audio"]] for it in chunk]).to(self.device)}
            if v["prompt"]:
                ids = prompt_ids(self.tok, chunk[0]["prompt"])
                if ids is not None:
                    kw["prompt_ids"] = ids.to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                seqs = self.whisper.generate(language="vi", task="transcribe", max_new_tokens=MAX_NEW_TOKENS,
                                             num_beams=v["num_beams"], do_sample=False, use_cache=True, **kw)
            for it, seq in zip(chunk, seqs):
                out[it["audio"]] = self.tok.decode(strip_to_answer(seq, sot), skip_special_tokens=True).strip()
        return out

    # ------------------------------------------------------------------ Gipformer
    def _gipformer(self, audios: list[str], root: Path) -> dict[str, str]:
        torch = self.torch
        feats = [self.gipft.fbank(root / a) for a in audios]
        x, xl = self.gipft.collate(feats, list(range(len(feats))), self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            enc, enc_lens = self.gip.forward_encoder(x, xl)
            hyps = self._mbs(model=self.gip, encoder_out=enc, encoder_out_lens=enc_lens, beam=4)
        return {a: self.sp.decode(h) for a, h in zip(audios, hyps)}

    # ------------------------------------------------------------------ one sample
    def transcribe_row(self, row: dict, root: Path) -> dict[str, dict]:
        """{audio: {"whisper": text, "gip": text}} for every user audio of the row (history turns + final)."""
        from lmlib.data import audio_paths
        from lmlib.whisper_decode import context_prompt

        root = Path(root)
        audios = audio_paths(row)
        gip_job = self._pool.submit(self._gipformer, audios, root)  # overlaps the Whisper decodes below
        feats = self._feats(audios, root)
        enc = self._encode(feats) if self.reuse_encoder else None
        greedy = self._whisper([{"audio": a, "prompt": ""} for a in audios[:-1]], feats, "greedy", enc)
        keep = audios if self.beam_last is None else audios[-(self.beam_last + 1):]
        items = [{"audio": a, "prompt": context_prompt(row, a, greedy)} for a in keep]
        beam = {a: greedy[a] for a in audios if a not in keep}  # older turns keep their greedy text
        # beam5_prompt decodes one audio at a time (bs 1), as in lm-A-053; the decodes do not depend on each other, so
        # several run in threads at once (same per-audio computation, the CPU-side kernel launches overlap)
        if self._beam_pool is not None and len(items) > 1:
            for r in self._beam_pool.map(lambda it: self._whisper([it], feats, "beam5_prompt", enc), items):
                beam.update(r)
        else:
            for it in items:
                beam.update(self._whisper([it], feats, "beam5_prompt", enc))
        empty = [a for a in audios if not beam[a].strip()]
        if empty:
            missing = [a for a in empty if a not in greedy]
            greedy.update(self._whisper([{"audio": a, "prompt": ""} for a in missing], feats, "greedy", enc))
            beam.update({a: greedy[a] for a in empty})
        gip = gip_job.result()
        return {a: {"whisper": beam[a], "gip": gip[a]} for a in audios}
