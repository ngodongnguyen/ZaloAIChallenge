"""Export a train/gipformer_ft.py checkpoint to the ONNX files sherpa-onnx loads (encoder/decoder/joiner, fp32 and int8).

Reuses the wrappers and export functions of icefall zipformer/export-onnx.py, so the files have the same inputs and names as the
ones shipped with Gipformer 1.5 (encoder.onnx, decoder.onnx, joiner.onnx, *.int8.onnx, tokens.txt, bpe.model).

  env gip, once:  python -m pip install --no-cache-dir onnx onnxruntime
  python scripts/gipformer_export_onnx.py --model-dir models/gipformer_final --out models/gipformer_final_onnx
  python scripts/gipformer_wer.py --holdout cache/holdout_all.txt --model-dir models/gipformer_final_onnx [--int8]
"""
import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "train"))
import gipformer_ft  # noqa: E402  (icefall path setup and the lhotse mock live there)


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--icefall-dir", default=str(Path.home() / "icefall"))
    icefall_dir = Path(pre.parse_known_args()[0].icefall_dir)
    gipformer_ft.setup_icefall(icefall_dir)

    import k2
    import torch
    from scaling_converter import convert_scaled_to_non_scaled
    from train import add_model_arguments, get_model, get_params

    # torch 2.8 re-traces the encoder to check it and aborts (TracingCheckError) because the two graphs differ only in value numbering;
    # the exported files are validated by WER (scripts/gipformer_wer.py) instead
    _trace = torch.jit.trace
    torch.jit.trace = lambda *a, **kw: _trace(*a, check_trace=False, **kw)

    spec = importlib.util.spec_from_file_location("icefall_export_onnx", icefall_dir / "egs/librispeech/ASR/zipformer/export-onnx.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)

    ap = argparse.ArgumentParser()
    ap.add_argument("--icefall-dir", default=str(icefall_dir))
    ap.add_argument("--model-dir", required=True, help="folder with model.pt, bpe.model, tokens.txt (from gipformer_ft.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--context-size", type=int, default=2)
    ap.add_argument("--no-int8", action="store_true")
    add_model_arguments(ap)
    args = ap.parse_args()

    src, out = Path(args.model_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    params = get_params()
    params.update(vars(args))
    table = k2.SymbolTable.from_file(str(src / "tokens.txt"))
    params.blank_id, params.unk_id = table["<blk>"], table["<unk>"]
    n = sum(1 for s in table.symbols if not s.startswith("#"))
    params.vocab_size = n - (1 if table["<blk>"] == 0 else 0) + 1

    model = get_model(params)
    ckpt = torch.load(src / "model.pt", map_location="cpu", weights_only=False)
    print(model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt, strict=False))
    model.eval()
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)

    encoder = ex.OnnxEncoder(encoder=model.encoder, encoder_embed=model.encoder_embed, encoder_proj=model.joiner.encoder_proj)
    decoder = ex.OnnxDecoder(decoder=model.decoder, decoder_proj=model.joiner.decoder_proj)
    joiner = ex.OnnxJoiner(output_linear=model.joiner.output_linear)

    ex.export_encoder_model_onnx(encoder, str(out / "encoder.onnx"), max_len=-1, dynamic_axes=1, use_int32_inputs=0, keep_x_lens=1, opset_version=13)
    ex.export_decoder_model_onnx(decoder, str(out / "decoder.onnx"), use_int32_inputs=0, dynamic_axes=1, opset_version=13)
    ex.export_joiner_model_onnx(joiner, str(out / "joiner.onnx"), dynamic_axes=1, opset_version=13)

    if not args.no_int8:
        q, T = ex.quantize_dynamic, ex.QuantType.QInt8
        q(model_input=str(out / "encoder.onnx"), model_output=str(out / "encoder.int8.onnx"), op_types_to_quantize=["MatMul"], weight_type=T)
        q(model_input=str(out / "decoder.onnx"), model_output=str(out / "decoder.int8.onnx"), op_types_to_quantize=["MatMul", "Gather"], weight_type=T)
        q(model_input=str(out / "joiner.onnx"), model_output=str(out / "joiner.int8.onnx"), op_types_to_quantize=["MatMul"], weight_type=T)

    for name in ("tokens.txt", "bpe.model"):
        shutil.copyfile(src / name, out / name)
    print("exported to", out)


if __name__ == "__main__":
    main()
