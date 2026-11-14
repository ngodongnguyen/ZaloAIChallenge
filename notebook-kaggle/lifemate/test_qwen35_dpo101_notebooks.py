"""CPU checks for lm-B-122 (lm-B-103 with the 101 pmask model as generator) and lm-sft-123 (lm-sft-108 on the lm-B-122 pairs)."""
import ast
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
GEN, GEN_BASE = ROOT / "dpo-gen101/lifemate_dpo_gen101.ipynb", ROOT / "dpo-gen/lifemate_dpo_gen.ipynb"
TRAIN, TRAIN_BASE = ROOT / "dpo-train101/lifemate_qwen35_dpo101.ipynb", ROOT / "dpo-pmask/lifemate_qwen35_dpo_pmask.ipynb"
SHA101 = "320fe2de19fca113f8138ef4bed61edcf139c2832880bb7dde39818c5150af86"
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


def code(path):
    return "\n".join(s for s in sources(path) if not s.startswith("%%writefile"))


class DpoGen101Tests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for p in (GEN, TRAIN):
            for s in sources(p):
                ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_libs_identical(self):
        lib = lambda p: [s for s in sources(p) if s.startswith("%%writefile")]
        self.assertEqual(lib(GEN), lib(GEN_BASE))
        self.assertEqual(lib(TRAIN), lib(TRAIN_BASE))

    def test_gen_only_policy_changes(self):
        new, old = config(GEN), config(GEN_BASE)
        for k in ("GEN", "SFT"):
            self.assertEqual(new[k], old[k])
        self.assertEqual({k: v for k, v in new["EXPECT"].items() if k != "policy_adapter_sha256"},
                         {k: v for k, v in old["EXPECT"].items() if k != "policy_adapter_sha256"})
        skip = ("experiment", "parent_run", "out_dir", "notes", "gen")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip},
                         {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["EXPECT"]["policy_adapter_sha256"], SHA101)
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_dpo_gen101")
        c = code(GEN)
        self.assertIn("'**/lm_q35_pmask/sft_q35_pmask/ckpt-000494'", c)
        for old_ref in ("lm_q35_rename/", "24e3f325", "q35_096"):
            self.assertNotIn(old_ref, c)
        # the prompt cell (examples sha 6e4e8077 in lm-sft-123) is untouched
        prompt = lambda p: next(s for s in sources(p) if "rename_examples(ex_real + ex_hist" in s)
        self.assertEqual(prompt(GEN), prompt(GEN_BASE))

    def test_train_only_pairs_change(self):
        new, old = config(TRAIN), config(TRAIN_BASE)
        for k in ("DPO", "AUG"):
            self.assertEqual(new[k], old[k])
        ne = {k: v for k, v in new["EXPECT"].items() if k != "pairs_policy_sha256"}
        oe = {k: v for k, v in old["EXPECT"].items() if k != "pairs_sha256"}
        self.assertEqual(ne, oe)
        self.assertEqual(new["EXPECT"]["pairs_policy_sha256"], SHA101)
        self.assertEqual(new["EXPECT"]["policy_adapter_sha256"], SHA101)
        skip = ("experiment", "parent_run", "out_dir", "notes")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip},
                         {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_q35_dpo101b")
        c = code(TRAIN)
        self.assertIn("'**/lm_dpo_gen101/pairs.jsonl'", c)
        self.assertIn("/**/lm_q35_dpo101b/dpo_q35'", c)
        for old_ref in ("'**/lm_dpo_gen/pairs.jsonl'", "/**/lm_q35_dpo101/dpo_q35'", "c167537e"):
            self.assertNotIn(old_ref, c)

    def test_pair_provenance_check(self):
        """The train notebook accepts pairs only from a gen run on 101 over the lm-B-103 prompts, with a matching file sha."""
        cell = next(s for s in sources(TRAIN) if "PAIRS_SRC = one(" in s)
        start = cell.index("GEN_RESULT = ")
        end = cell.index("print('cặp lm-B-122:'")
        snippet = cell[start:end]

        def run(policy, examples, pairs_sha, file_sha):
            import tempfile
            d = Path(tempfile.mkdtemp())
            (d / "pairs.jsonl").write_text("x")
            (d / "RESULT.json").write_text(json.dumps({"examples_sha256": examples, "pairs_sha256": pairs_sha}))
            (d / "input_report.json").write_text(json.dumps({"policy_adapter_sha256": policy}))
            ns = {"json": json, "PAIRS_SRC": d / "pairs.jsonl", "sha256_file": lambda p: file_sha,
                  "EXPECT": dict(config(TRAIN)["EXPECT"])}
            exec(snippet, ns)
            return ns["EXPECT"]["pairs_sha256"]

        ex = config(TRAIN)["EXPECT"]["examples_sha256"]
        self.assertEqual(run(SHA101, ex, "abc", "abc"), "abc")
        with self.assertRaises(RuntimeError):
            run("24e3f325", ex, "abc", "abc")  # pairs of 096 (lm-B-103)
        with self.assertRaises(RuntimeError):
            run(SHA101, "other", "abc", "abc")
        with self.assertRaises(RuntimeError):
            run(SHA101, ex, "abc", "def")

    def test_btc_equivalent_filter(self):
        """Pairs whose rejected answer still matches under the BTC rules are dropped; write extras and real errors stay."""
        import types
        cells = sources(TRAIN)
        pkg = types.ModuleType("lmlib"); pkg.__path__ = []
        saved = {k: sys.modules.get(k) for k in ("lmlib", "lmlib.common", "lmlib.agent")}
        sys.modules["lmlib"] = pkg
        try:
            for name in ("common", "agent"):
                src = next(s for s in cells if s.startswith(f"%%writefile /kaggle/working/lib/lmlib/{name}.py"))
                mod = types.ModuleType("lmlib." + name)
                sys.modules["lmlib." + name] = mod
                exec(src.split("\n", 1)[1], mod.__dict__)
            cell = next(s for s in cells if "def btc_equivalent" in s)
            ns = {"raw_catalog": json.loads((ROOT.parents[1] / "dataset/lifemate/train+public_test/train/train_tools_catalog.json").read_text())
                  if (ROOT.parents[1] / "dataset/lifemate/train+public_test/train/train_tools_catalog.json").exists() else None}
            if ns["raw_catalog"] is None:
                self.skipTest("local train catalog missing")
            exec(cell[cell.index("import random"):cell.index("def rename_examples")], ns)
            exec(cell[cell.index("from collections import Counter\n# Bỏ cặp"):cell.index("# 1 cặp mỗi prompt")], ns)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        eq = ns["btc_equivalent"]
        call = lambda n, a: json.dumps({"name": n, "arguments": a}, ensure_ascii=False)
        self.assertTrue(eq({"kind": "read", "chosen": call("bike_rental.find_bikes", {}),
                            "rejected": call("bike_rental.find_bikes", {"near": "Chợ Hôm"})}))
        # renamed app (rename_examples style) still resolves to its own schema
        self.assertTrue(eq({"kind": "read", "chosen": call("smart_home_app.getStatus", {}),
                            "rejected": call("smart_home_app.getStatus", {"room": "phòng khách"})}))
        self.assertFalse(eq({"kind": "read", "chosen": call("bike_rental.find_bikes", {"near": "Chợ Hôm"}),
                             "rejected": call("bike_rental.find_bikes", {})}))  # missing gold value
        self.assertFalse(eq({"kind": "read", "chosen": call("bike_rental.find_bikes", {}),
                             "rejected": call("bike_rental.find_bikes", {"bogus": 1})}))  # key not in schema
        self.assertFalse(eq({"kind": "write", "chosen": call("reminders.create", {"content": "a", "time": "08:00"}),
                             "rejected": call("reminders.create", {"content": "a", "time": "08:00", "note": "x"})}))
        self.assertTrue(eq({"kind": "ask", "chosen": call("sys.ask_missing_info", {"tool_name": "x.y", "params": ["a", "b"]}),
                            "rejected": call("sys.ask_missing_info", {"tool_name": "x.y", "params": ["b", "a"]})}))
        self.assertTrue(eq({"kind": "done", "chosen": '{"done": true}', "rejected": '{"name": "done", "arguments": {}}'}))

    def test_kaggle_metadata(self):
        g, t = load(GEN)["metadata"]["kaggle"], load(TRAIN)["metadata"]["kaggle"]
        self.assertEqual([d.get("sourceId") for d in g["dataSources"]], [21271194, 363490930, 368636159])
        for m in (g, t):
            self.assertTrue(m["isInternetEnabled"] and m["isGpuEnabled"])
            self.assertEqual(m["accelerator"], "nvidiaTeslaT4")
        for nb, slug, ks in ((GEN, "lifemate-dpo-gen101", "lifemate-qwen35-pmask"), (TRAIN, "lifemate-qwen35-dpo101", "lifemate-dpo-gen101")):
            meta_path = nb.parent / "kernel-metadata.json"
            if meta_path.exists():  # gitignored, local only
                meta = json.loads(meta_path.read_text())
                self.assertTrue(meta["id"].endswith("/" + slug))
                self.assertEqual(meta["code_file"], nb.name)
                self.assertTrue(meta["enable_internet"])
                self.assertTrue(any(s.endswith("/" + ks) for s in meta["kernel_sources"]))


if __name__ == "__main__":
    unittest.main()
