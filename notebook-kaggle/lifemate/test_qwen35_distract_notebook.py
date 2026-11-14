"""CPU checks for lm-sft-117: lm-sft-101 (pmask) + distractor apps + opaque app_NN.fK renaming, labels kept from train gold."""
import ast
import contextlib
import io
import json
import os
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NOTEBOOK = ROOT / "agent-qwen35-distract/lifemate_qwen35_distract.ipynb"
BASE = ROOT / "agent-qwen35-pmask/lifemate_qwen35_pmask.ipynb"
TRAIN_DIR = Path(os.environ.get("LIFEMATE_TRAIN", ROOT.parents[1] / "dataset/lifemate/train+public_test/train"))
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


def train_cell(path):
    return next(s for s in sources(path) if s.startswith("def history_rows"))


class DistractNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_augmentation_changes(self):
        new, old = config(NOTEBOOK), config(BASE)
        self.assertEqual(new["EXPECT"], old["EXPECT"])
        self.assertEqual({k: v for k, v in new["SFT"].items() if k not in ("opaque", "distract_p", "distract_max")}, old["SFT"])
        self.assertEqual((new["SFT"]["opaque"], new["SFT"]["distract_p"], new["SFT"]["distract_max"]), (True, 0.3, 3))
        skip = ("experiment", "parent_run", "out_dir", "notes")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip},
                         {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_q35_distract")
        lib = lambda p: [s for s in sources(p) if s.startswith("%%writefile")]
        self.assertEqual(lib(NOTEBOOK), lib(BASE))
        others = lambda p: [s for s in sources(p) if not s.startswith(("%%writefile", "CONFIG = {", "def history_rows"))]
        self.assertEqual([s.replace("so LB với 67.54 (lm-sft-101)", "so LB với 65.99 (lm-B-089)") for s in others(NOTEBOOK)], others(BASE))

    def test_own_dirs(self):
        code = train_cell(NOTEBOOK)
        self.assertIn("SFT_DIR = OUT / 'sft_q35_distract'", code)
        self.assertIn("/**/sft_q35_distract' for d", code)
        self.assertNotIn("pmask", code)

    def test_kaggle_metadata(self):
        k = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertEqual(k, load(BASE)["metadata"]["kaggle"])
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        base = json.loads((BASE.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"].split("/")[-1], meta["code_file"], meta["enable_internet"]),
                         ("lifemate-qwen35-distract", NOTEBOOK.name, True))
        self.assertEqual({k: v for k, v in meta.items() if k not in ("id", "title", "code_file")},
                         {k: v for k, v in base.items() if k not in ("id", "title", "code_file")})


@unittest.skipUnless((TRAIN_DIR / "train.jsonl").exists(), "local train set missing")
class DistractAugmentationTests(unittest.TestCase):
    """Runs the real training cell (up to writing examples.jsonl) on the local train set with gold transcripts."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        for s in sources(NOTEBOOK):
            if s.startswith("%%writefile /kaggle/working/lib/"):
                head, body = s.split("\n", 1)
                dst = tmp / head.split("/kaggle/working/", 1)[1]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(body, encoding="utf-8")
        sys.path.insert(0, str(tmp / "lib"))
        for name in list(sys.modules):
            if name == "lmlib" or name.startswith("lmlib."):
                del sys.modules[name]
        from lmlib.data import load_rows

        cell = train_cell(NOTEBOOK)
        cell = cell.split("ex_path = SFT_DIR", 1)[0]
        cell = re.sub(r"if latest_checkpoint\(\[INIT_DIR\]\).*?\n.*?\n", "", cell)
        ns = config(NOTEBOOK)
        ns.update(TRAIN_DIR=TRAIN_DIR, train_rows=load_rows(TRAIN_DIR), TRAIN_NOISY=None, OUT=tmp, json=json)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(cell, ns)
        cls.ns, cls.log = ns, out.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_and_styles(self):
        ns = self.ns
        self.assertEqual((len(ns["ex_real"]), len(ns["ex_hist"])), (4869, 3022))
        used = ns["DISTRACT_USED"]
        self.assertGreater(sum(v for k, v in used.items() if k), 500)
        opaque = [e for e in ns["ex"] if re.search(r'"name": "app_\d+\.f\d+"', e["target"])]
        self.assertGreater(len(opaque), 300)

    def test_distractors_keep_label_and_avoid_used_groups(self):
        ns = self.ns
        raw = ns["raw_catalog"]
        group = {a["id"]: a.get("group") for a in raw["apps"]}
        for r in ns["train_rows"]:
            r2, add = ns["add_distractors"](r, raw, random.Random(f"dapps:2:{r['id']}"), 3)
            self.assertEqual(r2["label"], r["label"])
            self.assertEqual(r2.get("history"), r.get("history"))
            self.assertEqual(list(r2["context"]["installed_apps"])[:len(r["context"]["installed_apps"])], list(r["context"]["installed_apps"]))
            if not add:
                continue
            self.assertLessEqual(len(r2["context"]["installed_apps"]), 18)
            calls = [c["name"] for c in r["label"]["tool_calls"]]
            self.assertTrue(any(not c.startswith("sys.") for c in calls))
            used = {group[c.split(".")[0]] for c in calls if not c.startswith("sys.")}
            for a in add:
                self.assertNotIn(a, r["context"]["installed_apps"])
                self.assertNotIn(group[a], used)

    def test_opaque_prompt_has_no_real_tool_names(self):
        ns = self.ns
        real = [t for t in ns["kinds"] if not t.startswith("sys.")]
        rx = re.compile(r"(?<![\w.])(?:" + "|".join(map(re.escape, real)) + r")(?!\w)")
        opaque = [e for e in ns["ex"] if re.search(r'"name": "app_\d+\.f\d+"', e["target"])]
        for e in opaque[:200]:
            self.assertIsNone(rx.search(e["messages"][1]["content"]), e["id"])

    def test_prompt_length_close_to_101(self):
        ns = self.ns
        longest = max(len(m["content"]) for e in ns["ex"] for m in e["messages"])
        mean = sum(len(e["messages"][1]["content"]) for e in ns["ex"]) / len(ns["ex"])
        print(f"\nprompt chars: mean {mean:.0f}, max {longest}")
        self.assertLess(longest, 22000)


if __name__ == "__main__":
    unittest.main()
