"""CPU checks for lm-sft-118: lm-sft-101 (pmask) + value substitution (hour / day / amount) replayed with the train simulator."""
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
NOTEBOOK = ROOT / "agent-qwen35-valsub/lifemate_qwen35_valsub.ipynb"
BASE = ROOT / "agent-qwen35-pmask/lifemate_qwen35_pmask.ipynb"
TRAIN_DIR = Path(os.environ.get("LIFEMATE_TRAIN", ROOT.parents[1] / "dataset/lifemate/train+public_test/train"))
# asr_train_noisy.shard0.jsonl of the Kaggle dataset lifemate-asr-noisy (download outside the repo)
NOISY = Path(os.environ.get("LIFEMATE_NOISY", "/nonexistent/asr_train_noisy.shard0.jsonl"))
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


class ValsubNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_valsub_changes(self):
        new, old = config(NOTEBOOK), config(BASE)
        self.assertEqual({k: v for k, v in new["EXPECT"].items() if k != "valsub"}, old["EXPECT"])
        self.assertEqual({k: v for k, v in new["SFT"].items() if k != "valsub"}, old["SFT"])
        self.assertIs(new["SFT"]["valsub"], True)
        skip = ("experiment", "parent_run", "out_dir", "notes")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip},
                         {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_q35_valsub")
        lib = lambda p: [s for s in sources(p) if s.startswith("%%writefile")]
        self.assertEqual(lib(NOTEBOOK), lib(BASE))
        others = lambda p: [s for s in sources(p) if not s.startswith(("%%writefile", "CONFIG = {", "def history_rows"))]
        self.assertEqual([s.replace("so LB với 67.54 (lm-sft-101)", "so LB với 65.99 (lm-B-089)") for s in others(NOTEBOOK)], others(BASE))

    def test_own_dirs_and_train_simulator_only(self):
        code = train_cell(NOTEBOOK)
        self.assertIn("SFT_DIR = OUT / 'sft_q35_valsub'", code)
        self.assertIn("/**/sft_q35_valsub' for d", code)
        self.assertNotIn("pmask", code)
        self.assertNotIn("PUBLIC_DIR", code)
        self.assertEqual(code.count("train_simulator("), 2)  # definition + the one call on TRAIN_DIR
        self.assertIn("SIM = train_simulator(TRAIN_DIR)", code)

    def test_kaggle_metadata(self):
        k = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertEqual(k, load(BASE)["metadata"]["kaggle"])
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        base = json.loads((BASE.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"].split("/")[-1], meta["code_file"], meta["enable_internet"]),
                         ("lifemate-qwen35-valsub", NOTEBOOK.name, True))
        self.assertEqual({k: v for k, v in meta.items() if k not in ("id", "title", "code_file")},
                         {k: v for k, v in base.items() if k not in ("id", "title", "code_file")})


@unittest.skipUnless((TRAIN_DIR / "train.jsonl").exists() and NOISY.exists(), "local train set or LIFEMATE_NOISY missing")
class ValsubAugmentationTests(unittest.TestCase):
    """Runs the real training cell (up to writing examples.jsonl) on the local train set and the real noisy transcripts."""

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
        from lmlib.asr import load_cache
        from lmlib.data import load_rows

        cell = train_cell(NOTEBOOK).split("ex_path = SFT_DIR", 1)[0]
        cell = re.sub(r"if latest_checkpoint\(\[INIT_DIR\]\).*?\n.*?\n", "", cell)
        ns = config(NOTEBOOK)
        ns.update(TRAIN_DIR=TRAIN_DIR, train_rows=load_rows(TRAIN_DIR), TRAIN_NOISY=load_cache([str(NOISY.parent)], "train", "noisy"),
                  OUT=tmp, json=json, sys=sys, Path=Path)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(cell, ns)
        cls.ns, cls.log = ns, out.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts(self):
        ns = self.ns
        self.assertEqual((len(ns["ex_real"]), len(ns["ex_hist"])), (4869, 3022))
        self.assertEqual(ns["VALSUB_USED"], ns["EXPECT"]["valsub"])
        self.assertEqual(len(ns["ex"]), 4869 + 3022 + len(ns["ex_var"]))
        self.assertNotIn("zaic_tools_train", sys.modules)
        self.assertNotIn("zaic_tools", sys.modules)
        print(f"\nvariant examples: {len(ns['ex_var'])}, total {len(ns['ex'])} = {-(-len(ns['ex']) // 16)} steps")

    def test_variants_replay_and_change_only_values(self):
        ns = self.ns
        orig = {r["id"]: r for r in ns["train_rows"] + ns["hist"]}
        sim = ns["train_simulator"](TRAIN_DIR)
        try:
            for v in ns["var_real"] + ns["var_hist"]:
                o = orig[v["id"].rsplit("~v", 1)[0]]
                res = sim.replay(v["id"].split("~")[0], v["label"]["tool_calls"])[0]
                self.assertEqual(res, v["label"]["tool_results"], v["id"])
                self.assertTrue(all(x.get("ok") for x in res if x.get("ok") is not None) or
                                [x.get("ok") for x in res] == [x.get("ok") for x in o["label"]["tool_results"]], v["id"])
                self.assertEqual([c["name"] for c in v["label"]["tool_calls"]], [c["name"] for c in o["label"]["tool_calls"]])
                self.assertNotEqual(v["label"]["tool_calls"], o["label"]["tool_calls"])
                self.assertEqual((v["history"], v["context"]), (o["history"], o["context"]))
                asr, asr0 = ns["TEXTS"][v["audio"]], ns["TRAIN_NOISY"][o["audio"]]
                self.assertNotEqual(asr, asr0, v["id"])
                # outside the changed value words the ASR transcript keeps its own errors
                strip = lambda t: re.sub(r"\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|nay|mai|ngày kia|ngày|hôm|\s+", "", t)
                self.assertEqual(strip(asr), strip(asr0), v["id"])
                for c, c0 in zip(v["label"]["tool_calls"], o["label"]["tool_calls"]):
                    self.assertEqual(set(c["arguments"] or {}), set(c0["arguments"] or {}))
        finally:
            for name in [m for m in sys.modules if m.startswith("zaic_tools_train")]:
                del sys.modules[name]

    def test_variant_examples_follow_the_new_values(self):
        ns = self.ns
        var = {e["id"]: e for e in ns["ex_var"]}
        v = next(r for r in ns["var_real"] if r["id"].endswith("~vhour"))
        first = var[f"{v['id']}#0"]
        self.assertIn(ns["TEXTS"][v["audio"]], first["messages"][1]["content"])
        steps = [json.loads(var[f"{v['id']}#{k}"]["target"]) for k in range(len(v["label"]["tool_calls"]))]
        # values follow the new gold (names may be masked when the sample is also picked for parameter renaming)
        self.assertEqual([list(s["arguments"].values()) for s in steps], [list((c["arguments"] or {}).values()) for c in v["label"]["tool_calls"]])


if __name__ == "__main__":
    unittest.main()
