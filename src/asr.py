import json
import os
from pathlib import Path

from config import ASR_MODEL


class ASR:
    def __init__(self, model_name=ASR_MODEL, cache_path=None):
        self.cache = {}
        if cache_path and Path(cache_path).exists():
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.cache[r["id"]] = r["text"]
        self.model_name = model_name
        self.pipe = None
        self.prompt = open(os.environ["ASR_PROMPT_FILE"], encoding="utf-8").read().strip() if os.environ.get("ASR_PROMPT_FILE") else None

    def _is_gipformer(self):
        d = Path(self.model_name)
        return d.is_dir() and any((d / f).exists() for f in ("encoder.onnx", "encoder.int8.onnx"))

    def _load_gipformer(self):
        """Fine-tuned Gipformer exported by scripts/gipformer_export_onnx.py (sherpa-onnx, CPU)."""
        import sherpa_onnx
        d = Path(self.model_name)
        suffix = ".int8.onnx" if os.environ.get("GIPFORMER_INT8") == "1" else ".onnx"
        self.sherpa = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / f"encoder{suffix}"), decoder=str(d / f"decoder{suffix}"), joiner=str(d / f"joiner{suffix}"),
            tokens=str(d / "tokens.txt"), num_threads=int(os.environ.get("GIPFORMER_THREADS", "4")), sample_rate=16000,
            feature_dim=80, decoding_method="modified_beam_search")

    def _transcribe_gipformer(self, wav_path):
        import soundfile as sf
        from vinum import digitize
        if getattr(self, "sherpa", None) is None:
            self._load_gipformer()
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        stream = self.sherpa.create_stream()
        stream.accept_waveform(sr, audio)
        self.sherpa.decode_stream(stream)
        t = digitize(stream.result.text.strip().lower())  # the model speaks numbers out; the LLM was trained on digits
        return t[:1].upper() + t[1:] + "." if t else t  # the LLM saw sentence case with a final dot, not the model's ALL CAPS

    def _load(self):
        import torch
        from transformers import pipeline
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            torch_dtype=torch.float16,
            device=0 if torch.cuda.is_available() else -1,
            chunk_length_s=30,
        )

    def nbest(self, wav_path, k):
        """k beam-search hypotheses, best first. The pipeline returns one text only, so call generate directly (clips are < 30 s)."""
        if self.pipe is None:
            self._load()
        import soundfile as sf
        import torch
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import torchaudio
            audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, 16000).numpy()
        feats = self.pipe.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(self.pipe.device, dtype=self.pipe.model.dtype)
        from transformers import GenerationMixin
        tk, model = self.pipe.tokenizer, self.pipe.model
        start = tk.convert_tokens_to_ids(["<|startoftranscript|>", "<|vi|>", "<|transcribe|>", "<|notimestamps|>"])
        dec = torch.tensor([start], device=model.device)
        with torch.no_grad():
            # Whisper's own generate() hands back the best beam repeated; the generic one returns k distinct beams
            seqs = GenerationMixin.generate(model, input_features=feats, decoder_input_ids=dec, num_beams=k,
                                            num_return_sequences=k, max_new_tokens=200)
        return [t.strip() for t in tk.batch_decode(seqs, skip_special_tokens=True)]

    def transcribe(self, wav_path, sample_id=None):
        if sample_id is not None and sample_id in self.cache:
            return self.cache[sample_id]
        if self._is_gipformer():
            return self._transcribe_gipformer(wav_path)
        if self.pipe is None:
            self._load()
        import soundfile as sf
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        kwargs = {"do_sample": False, "num_beams": 1, "language": "vi", "task": "transcribe"}
        if self.prompt:  # domain words as the previous context nudge Whisper towards them
            kwargs["prompt_ids"] = self.pipe.tokenizer.get_prompt_ids(self.prompt, return_tensors="pt").to(self.pipe.device)
        out = self.pipe({"raw": audio, "sampling_rate": sr}, generate_kwargs=kwargs)
        text = out["text"].strip()
        return text[len(self.prompt):].strip() if self.prompt and text.startswith(self.prompt) else text
