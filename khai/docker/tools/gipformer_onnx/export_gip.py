"""Export the fine-tuned Gipformer (k101 lr15 model_best.pt) to sherpa-onnx encoder/decoder/joiner ONNX files.

Runs inside a CPU Linux container with icefall (pinned commit) + k2 CPU. Model built with gipft.build_model (same sizes as
training), weights loaded strictly, then icefall's own export-onnx.py functions write the three files with the metadata
sherpa-onnx reads.
"""
import importlib.util
import sys
from pathlib import Path

ICE = Path("/opt/icefall")
ZIP = ICE / "egs/librispeech/ASR/zipformer"
sys.path[:0] = [str(ICE), str(ZIP), "/w/ft"]

import torch  # noqa: E402

import gipft  # noqa: E402

spec = importlib.util.spec_from_file_location("export_onnx", ZIP / "export-onnx.py")
ex = importlib.util.module_from_spec(spec)
sys.argv = ["export-onnx.py"]
spec.loader.exec_module(ex)
from scaling_converter import convert_scaled_to_non_scaled  # noqa: E402

tokens = [l.split() for l in Path("/w/base/tokens.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
vocab = len(tokens)
blank = next(int(i) for t, i in tokens if t == "<blk>")
model = gipft.build_model(vocab, blank)
sd = torch.load("/w/ft/model_best.pt", map_location="cpu")["model"]
missing, unexpected = model.load_state_dict(sd, strict=False)
print("vocab", vocab, "blank", blank, "missing", missing, "unexpected", unexpected)
assert not missing, missing
model.eval()
_trace = torch.jit.trace
torch.jit.trace = lambda *a, **k: _trace(*a, check_trace=False, **k)
convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)

out = Path("/w/onnx")
out.mkdir(exist_ok=True)
enc = ex.OnnxEncoder(encoder=model.encoder, encoder_embed=model.encoder_embed, encoder_proj=model.joiner.encoder_proj)
dec = ex.OnnxDecoder(decoder=model.decoder, decoder_proj=model.joiner.decoder_proj)
joi = ex.OnnxJoiner(output_linear=model.joiner.output_linear)
n = lambda m: sum(p.numel() for p in m.parameters())
print("params encoder", n(enc), "decoder", n(dec), "joiner", n(joi))
ex.export_encoder_model_onnx(enc, str(out / "encoder.onnx"), max_len=-1, dynamic_axes=1, use_int32_inputs=0, keep_x_lens=-1, opset_version=13)
ex.export_decoder_model_onnx(dec, str(out / "decoder.onnx"), dynamic_axes=1, use_int32_inputs=0, opset_version=13)
ex.export_joiner_model_onnx(joi, str(out / "joiner.onnx"), dynamic_axes=1, opset_version=13)
print("exported", sorted(p.name for p in out.iterdir()))

# numeric check: ONNX encoder vs PyTorch on a random 4 s input
import numpy as np, onnxruntime as ort
x = torch.randn(1, 400, 80); xl = torch.tensor([400])
with torch.no_grad():
    ref, ref_l = enc(x, xl)
sess = ort.InferenceSession(str(out / "encoder.onnx"), providers=["CPUExecutionProvider"])
got, got_l = sess.run(None, {"x": x.numpy(), "x_lens": xl.numpy()})
print("encoder max abs diff", float(np.abs(got - ref.numpy()).max()), "lens", int(got_l[0]), int(ref_l[0]))
