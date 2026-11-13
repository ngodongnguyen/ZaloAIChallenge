"""Two ASR passes per sample, the same recipes as the transcripts behind LB 67.58 (lm-sft-107):

* Whisper: PhoWhisper-large fine-tuned on train (lm-A-053, LoRA merged), fp16 + autocast.
  Earlier user turns are first decoded greedy; every audio of the sample is then decoded with `beam5_prompt`
  (5 beams, prompt = profile name + tool-result names + earlier turns, lmlib.whisper_decode.context_prompt).
  An empty beam output keeps the greedy text.
* Gipformer 1.5 (Zipformer RNN-T, icefall) fine-tuned on train (lm-A-059), modified beam search beam 4, fp16 autocast.

Both texts are merged by lmlib.dualtext.dual ("[ASR 2: ...]" when Gipformer hears other words).
Only the sample's own audio and its context/history are used; no file outside the sample is read.
"""
from __future__ import annotations

import sys
from pathlib import Path


class ASREngine:
    def __init__(self, whisper_dir: str, gip_dir: str, icefall_dir: str, device: str = "cuda"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.torch, self.device = torch, device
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

    # ------------------------------------------------------------------ Whisper
    def _whisper(self, items: list[dict], root: Path, variant: str) -> dict[str, str]:
        from lmlib.whisper_decode import decode_items

        return decode_items(self.whisper, self.tok, self.fe, items, root, variant, self.device) if items else {}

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
        greedy = self._whisper([{"audio": a, "prompt": ""} for a in audios[:-1]], root, "greedy")
        items = [{"audio": a, "prompt": context_prompt(row, a, greedy)} for a in audios]
        beam = {}
        for it in items:  # beam5_prompt decodes one audio at a time (bs 1), as in lm-A-053
            beam.update(self._whisper([it], root, "beam5_prompt"))
        empty = [a for a in audios if not beam[a].strip()]
        if empty:
            missing = [a for a in empty if a not in greedy]
            greedy.update(self._whisper([{"audio": a, "prompt": ""} for a in missing], root, "greedy"))
            beam.update({a: greedy[a] for a in empty})
        gip = self._gipformer(audios, root)
        return {a: {"whisper": beam[a], "gip": gip[a]} for a in audios}
