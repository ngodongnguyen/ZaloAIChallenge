"""CPU checks for lm-T-114 (TPU v5e-8 smoke for Qwen3.5 LoRA training). The TPU parts themselves only run on Kaggle."""
import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NB = ROOT / "tpu-smoke/lifemate_tpu_smoke.ipynb"
DPO = ROOT / "dpo-train/lifemate_qwen35_dpo.ipynb"
sys.dont_write_bytecode = True


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(path):
    return ["".join(c["source"]) for c in load(path)["cells"] if c["cell_type"] == "code"]


def config():
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(next(s for s in sources(NB) if s.startswith("CONFIG = {")), ns)
    return ns


def has_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class TpuSmokeTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NB):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_libs_are_the_107_ones(self):
        lib = lambda p: [s for s in sources(p) if s.startswith("%%writefile /kaggle/working/lib/lmlib/")]
        self.assertEqual(lib(NB), lib(DPO))

    def test_config_matches_107_lora(self):
        ns, dpo = config(), {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(next(s for s in sources(DPO) if s.startswith("CONFIG = {")), dpo)
        c = ns["CONFIG"]
        self.assertEqual((c["lora_r"], c["lora_alpha"], c["lora_dropout"], c["target_modules"]),
                         (dpo["DPO"]["lora_r"], dpo["DPO"]["lora_alpha"], dpo["DPO"]["lora_dropout"], dpo["DPO"]["target_modules"]))
        self.assertEqual((c["model"], c["revision"]), (dpo["CONFIG"]["llm"]["model"], dpo["CONFIG"]["llm"]["revision"]))
        self.assertEqual(ns["EXPECT"]["adapter_107_sha256"][:8], "58c1a0b2")
        self.assertAlmostEqual(c["t4_seq_per_s"], 32 / 183.8)

    def test_main_process_never_touches_tpu(self):
        main = "\n".join(s for s in sources(NB) if not s.startswith("%%writefile"))
        self.assertNotIn("torch_xla.core", main)
        self.assertNotIn("xla_device", main)
        self.assertIn('TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"', main)

    def test_kaggle_metadata(self):
        k = load(NB)["metadata"]["kaggle"]
        self.assertTrue(k["isInternetEnabled"])
        self.assertFalse(k["isGpuEnabled"])
        self.assertEqual(k["accelerator"], "tpuV5e8")
        self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
        self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"}, {368637997})
        meta = json.loads((NB.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"], meta["code_file"], meta["enable_tpu"], meta["enable_gpu"], meta["machine_shape"], meta["enable_internet"]),
                         ("kitnehi1211/lifemate-tpu-smoke", NB.name, True, False, "TpuV5E8", True))
        self.assertIn("kitnehi1211/lifemate-qwen35-dpo", meta["kernel_sources"])

    def test_verdict_cell(self):
        cell = next(s for s in sources(NB) if s.startswith("L = str(CONFIG['dp_length'])"))
        base = dict(config(), VERS={}, SINGLE_CODE=0, DP_CODE=0, time=__import__("time"), json=json, SESSION_STARTED_EPOCH=0.0)
        good_single = {"devices": 8, "numerics_ok": True, "adapter_same_shapes": True, "adapter_finite": True, "steps": {"4096": {"steady_s": 4.0}}}
        cases = [({"world": 8, "steady_s": 5.0, "replicas_equal": True}, good_single, True),      # 1.6 chuỗi/s ≈ 9× T4
                 ({"world": 8, "steady_s": 40.0, "replicas_equal": True}, good_single, False),    # 0.2 chuỗi/s < 3×
                 ({}, good_single, False),                                                         # 8 chip chưa chạy được
                 ({"world": 8, "steady_s": 5.0, "replicas_equal": True}, dict(good_single, numerics_ok=False), False)]
        for dp, single, want in cases:
            out = Path(tempfile.mkdtemp())
            ns = dict(base, DP=dp, SINGLE=single, OUT=out,
                      atomic_write_json=lambda p, o: Path(p).write_text(json.dumps(o)))
            with contextlib.redirect_stdout(io.StringIO()):
                exec(cell, ns)
            self.assertEqual(ns["go"], want, dp)
            self.assertEqual(json.loads((out / "RESULT.json").read_text())["go"], want)

    @unittest.skipUnless(has_torch(), "needs torch")
    def test_example_padding(self):
        script = next(s for s in sources(NB) if s.startswith("%%writefile /kaggle/working/tpu_smoke.py")).split("\n", 1)[1]
        d = Path(tempfile.mkdtemp())
        (d / "ex.json").write_text(json.dumps({"input_ids": list(range(10, 60)), "labels": [-100] * 45 + list(range(55, 60))}))
        (d / "cfg.json").write_text(json.dumps({"out_dir": str(d), "example_path": str(d / "ex.json")}))
        ns = {"__name__": "smoke"}
        argv = sys.argv
        sys.argv = ["tpu_smoke.py", "single", str(d / "cfg.json")]
        try:
            exec(script, ns)
        finally:
            sys.argv = argv
        ids, labels = ns["example"](128)
        self.assertEqual(tuple(ids.shape), (1, 128))
        self.assertEqual(ids[0, -5:].tolist(), list(range(55, 60)))
        self.assertEqual(int((labels != -100).sum()), 5)
        ids, _ = ns["example"]()
        self.assertEqual(ids.shape[1], 50)


if __name__ == "__main__":
    unittest.main()
