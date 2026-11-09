"""CPU checks for the weight-average notebook: lm-sft-073's dev run with the mean of models 064 and 073."""
import ast
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NOTEBOOK = ROOT / "agent-qwen35-avg/lifemate_qwen35_avg.ipynb"
HISTORY = ROOT / "agent-qwen35-history/lifemate_qwen35_history.ipynb"
sys.dont_write_bytecode = True


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(path):
    return ["".join(c["source"]) for c in load(path)["cells"] if c["cell_type"] == "code"]


def config(path):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(next(s for s in sources(path) if s.startswith("CONFIG = {")), ns)
    return ns


def libs(path):
    return {s.splitlines()[0]: s for s in sources(path) if s.startswith("%%writefile")}


def code(path):
    return "\n".join(s for s in sources(path) if not s.startswith("%%writefile"))


class AvgNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_the_model_changes_from_history_run(self):
        new, old = config(NOTEBOOK)["CONFIG"], config(HISTORY)["CONFIG"]
        for key in set(new) | set(old):
            if key not in ("experiment", "parent_run", "out_dir"):
                self.assertEqual(new[key], old[key], key)
        self.assertEqual(libs(NOTEBOOK), libs(HISTORY))

    def test_inputs_pin_both_models(self):
        kaggle = load(NOTEBOOK)["metadata"]["kaggle"]
        ids = [d["sourceId"] for d in kaggle["dataSources"]]
        self.assertEqual(ids[-2:], [366152398, 366312051])
        self.assertNotIn(365345962, ids)
        self.assertTrue(kaggle["isInternetEnabled"] and kaggle["isGpuEnabled"])
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        self.assertEqual(meta["code_file"], NOTEBOOK.name)
        self.assertEqual(meta["dataset_sources"], ["thanhkhil/zaloai-lifemate-dataset"])
        self.assertEqual(len(meta["kernel_sources"]), len(ids) - 1)

    def test_does_not_train(self):
        text = code(NOTEBOOK)
        for word in ("q35ddp", "build_examples", "history_rows", "/kaggle/working/submission"):
            self.assertNotIn(word, text)

    def test_cell_order(self):
        text = code(NOTEBOOK)
        steps = ["prepare(CONFIG, OUT)", "snapshot_download", "'lmlib.qwen35smoke'".replace("'", '"'), "average_checkpoints(MERGED_DIRS", "launch(str(cfg_path)", "paired(REFS"]
        for a, b in zip(steps, steps[1:]):
            self.assertLess(text.index(a), text.index(b), (a, b))

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])

    def test_average_on_tiny_checkpoints(self):
        try:
            import torch
            from safetensors.torch import load_file, save_file
        except ImportError:
            self.skipTest("needs torch and safetensors")
        text = code(NOTEBOOK)
        fn = ast.get_source_segment(text, next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "average_checkpoints"))
        ns = {"torch": torch, "load_file": load_file, "save_file": save_file, "Path": Path, "shutil": shutil}
        exec(fn, ns)
        d = Path(tempfile.mkdtemp())
        same = torch.tensor([1.5, 2.5], dtype=torch.bfloat16)
        for name, v in (("a", 1.0), ("b", 2.0)):
            (d / name).mkdir()
            (d / name / "config.json").write_text("{}")
            save_file({"text": torch.full((3, 2), v, dtype=torch.float16), "vision": same}, str(d / name / "m.safetensors"), metadata={"format": "pt"})
        rep = ns["average_checkpoints"]([d / "a", d / "b"], d / "avg")
        out = load_file(str(d / "avg" / "m.safetensors"))
        self.assertEqual(rep, {"changed": 1, "params": 8})
        self.assertTrue(torch.equal(out["text"], torch.full((3, 2), 1.5, dtype=torch.float16)))
        self.assertEqual(out["text"].dtype, torch.float16)
        self.assertTrue(torch.equal(out["vision"], same))
        self.assertTrue((d / "avg" / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
