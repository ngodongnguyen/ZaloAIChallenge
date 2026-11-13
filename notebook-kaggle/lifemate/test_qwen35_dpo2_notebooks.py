"""CPU checks for DPO round 2: lm-B-112 (pairs from the 107 model + "app not installed" prompts) and lm-sft-113 (DPO from 107).

The rebuild test runs the prompt cells of both notebooks on the local train set (gold transcripts stand in for the noisy cache)
and checks that lm-sft-113 rebuilds exactly the prompts lm-B-112 answered."""
import ast
import contextlib
import hashlib
import importlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
GEN2 = ROOT / "dpo-gen2/lifemate_dpo_gen2.ipynb"
GEN = ROOT / "dpo-gen/lifemate_dpo_gen.ipynb"
TRAIN2 = ROOT / "dpo-train2/lifemate_qwen35_dpo2.ipynb"
TRAIN = ROOT / "dpo-train/lifemate_qwen35_dpo.ipynb"
DATA = ROOT.parent.parent / "dataset/lifemate/train+public_test/train"
SHA107 = "58c1a0b23185e102da95433b1db991db8550a8134d2ed696162d43c52919e37b"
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


def prompt_cell(path):
    return next(s for s in sources(path) if s.startswith("def history_rows"))


def import_lib(path, pkg_name):
    d = tempfile.mkdtemp()
    pkg = Path(d) / pkg_name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for head, body in libs(path).items():
        if "/lib/lmlib/" in head:
            (pkg / Path(head.split()[1]).name).write_text(body.split("\n", 1)[1], encoding="utf-8")
    sys.path.insert(0, d)
    return pkg_name


class Gen2NotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for p in (GEN2, TRAIN2):
            for s in sources(p):
                ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_gen2_changes(self):
        new, old = config(GEN2), config(GEN)
        self.assertEqual(libs(GEN2), libs(GEN))
        skip = ("experiment", "parent_run", "out_dir", "notes", "gen")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip}, {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["SFT"], old["SFT"])
        self.assertEqual(new["GEN"], dict(old["GEN"], seed=11, n_samples=6, wallclock_s=6 * 3600, max_rejected=3))
        self.assertEqual(new["EXPECT"]["policy_adapter_sha256"], SHA107)
        self.assertEqual(new["EXPECT"]["examples"], {"real": 4869, "history": 3022, "irrelevance": 186})
        code = "\n".join(s for s in sources(GEN2) if not s.startswith("%%writefile"))
        self.assertIn("'**/lm_q35_dpo/dpo_q35/ckpt-000083'", code)
        self.assertNotIn("lm_q35_rename/", code)
        self.assertNotIn("24e3f325", code)

    def test_train2_changes(self):
        new, old = config(TRAIN2), config(TRAIN)
        self.assertEqual(libs(TRAIN2), libs(TRAIN))
        self.assertEqual(new["DPO"], dict(old["DPO"], lr=3e-5, max_pairs=1700))
        self.assertEqual(new["AUG"], dict(old["AUG"], seed=11))
        self.assertEqual(new["AUG"]["seed"], config(GEN2)["GEN"]["seed"])
        for k in ("asr_prob", "aug", "drop_p", "shuffle_p", "rename_p"):
            self.assertEqual(new["AUG"][k], config(GEN2)["SFT"][k], k)
        skip = ("experiment", "parent_run", "out_dir", "notes")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip}, {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_q35_dpo2")
        e = new["EXPECT"]
        self.assertEqual((e["policy_adapter_sha256"], e["pairs_sha256"], e["examples_sha256"]), (SHA107, "86caad914e7627e6579c3dec6a58e3fcd71a6b8bdaffede9df7499cfe803a8ad",
                                                                                                "9b62ab4391039c04079ba320a95305241fa8aeb037131e4429abe80d98104d65"))
        self.assertEqual(e["examples"], config(GEN2)["EXPECT"]["examples"])
        self.assertEqual(e["dual_cache_sha256"], old["EXPECT"]["dual_cache_sha256"])
        code = "\n".join(s for s in sources(TRAIN2) if not s.startswith("%%writefile"))
        for want in ("'**/lm_q35_dpo/dpo_q35/ckpt-000083'", "'**/lm_dpo_gen2/pairs.jsonl'", "'**/lm_dpo_gen2/RESULT.json'", "/**/lm_q35_dpo2/dpo_q35'"):
            self.assertIn(want, code)
        for gone in ("lm_q35_rename/", "/**/lm_q35_dpo/dpo_q35'", "24e3f325", "'**/lm_dpo_gen/pairs.jsonl'"):
            self.assertNotIn(gone, code)

    def test_prompt_helpers_identical(self):
        a, b = prompt_cell(GEN2), prompt_cell(TRAIN2)
        for fn in ("def history_rows", "def rename_examples", "def irrelevance_rows"):
            self.assertEqual(a.split(fn, 1)[1].split("\n\n\n", 1)[0], b.split(fn, 1)[1].split("\n\n\n", 1)[0], fn)
        self.assertIn("random.Random(f\"dpogen:{GEN['seed']}\").shuffle(ex)", a)
        self.assertIn("random.Random(f\"dpogen:{AUG['seed']}\").shuffle(ex)", b)

    def test_kaggle_metadata(self):
        for nb, slug, srcs in ((GEN2, "lifemate-dpo-gen2", {"kitnehi1211/build-wheels", "kitnehi1211/lifemate-qwen35-dpo"}),
                               (TRAIN2, "lifemate-qwen35-dpo2", {"kitnehi1211/lifemate-qwen35-dpo", "kitnehi1211/lifemate-dpo-gen2",
                                                                "kitnehi1211/lifemate-qwen35-large", "kitnehi1211/lifemate-gipformer-full"})):
            k = load(nb)["metadata"]["kaggle"]
            self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
            self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
            self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"}, {363490930, 368637997})
            meta = json.loads((nb.parent / "kernel-metadata.json").read_text())
            self.assertEqual((meta["id"], meta["code_file"], meta["enable_internet"]), (f"kitnehi1211/{slug}", nb.name, True))
            self.assertTrue(srcs <= set(meta["kernel_sources"]))
            self.assertIn("kitnehi1211/lifemate-asr-noisy", meta["dataset_sources"])


@unittest.skipUnless((DATA / "train.jsonl").exists(), "needs the local train set")
class RebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pkg = import_lib(GEN2, "dpo2lib")
        for name in list(sys.modules):
            if name == "lmlib" or name.startswith("lmlib."):
                del sys.modules[name]
        sys.modules["lmlib"] = importlib.import_module(pkg)
        for m in ("common", "agent", "sft", "dpogen", "scorer", "data"):
            sys.modules[f"lmlib.{m}"] = importlib.import_module(f"{pkg}.{m}")
        cls.tmp = Path(tempfile.mkdtemp())
        cls.rows = [json.loads(l) for l in (DATA / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        g = config(GEN2)
        ns = dict(g, json=json, Path=Path, TRAIN_DIR=DATA, TRAIN_NOISY={}, train_rows=cls.rows, OUT=cls.tmp)
        code = prompt_cell(GEN2).replace("Path('/tmp/dpo/examples.jsonl')", f"Path({str(cls.tmp / 'gen' / 'examples.jsonl')!r})")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, ns)
        cls.gen = ns

    def test_irrelevance_prompts(self):
        g = self.gen
        self.assertEqual(len(g["ex_irr"]), 186)
        irr = {r["id"]: r for r in g["irr"]}
        orig = {r["id"]: r for r in self.rows}
        for e in g["ex_irr"]:
            sid = e["id"].split("#")[0]
            self.assertEqual((e["id"], e["target"], g["KINDS"][e["id"]]), (f"{sid}#done", '{"done": true}', "irr"))
            r, o = irr[sid], orig[sid.replace("~irr", "")]
            gone = set(o["context"]["installed_apps"]) - set(r["context"]["installed_apps"])
            self.assertEqual(len(gone), 1)
            app = gone.pop()
            self.assertTrue(all(c["name"].split(".")[0] == app for c in o["label"]["tool_calls"] if not c["name"].startswith("sys.")))
            tools = e["messages"][-1]["content"].split("# DANH SÁCH TOOL")[1].split("# LỊCH SỬ HỘI THOẠI")[0]
            self.assertNotIn(f"\n## {app} —", tools)
            self.assertNotIn(f"\n- {app}.", tools)
        # các prompt khác y hệt cách dựng của lm-B-103 (chỉ đổi seed)
        self.assertEqual(sum(1 for e in g["ex"] if "~irr" in e["id"]), 186)
        self.assertEqual(len(g["ex"]), 4869 + 3022 + 186)

    def test_train2_rebuilds_the_same_prompts_and_picks_pairs(self):
        g = self.gen
        ex_sha = hashlib.sha256((self.tmp / "gen" / "examples.jsonl").read_bytes()).hexdigest()
        by_id = {e["id"]: e for e in g["ex"]}
        rng = random.Random(0)
        ids = rng.sample(sorted(by_id), 40) + [e["id"] for e in g["ex_irr"][:3]]
        recs = [{"id": i, "status": "completed", "target": by_id[i]["target"], "greedy": "rác" if n % 3 == 0 else by_id[i]["target"],
                 "greedy_judge": "invalid" if n % 3 == 0 else "ok", "samples": [f"sai {n}", f"sai {n} b", by_id[i]["target"]],
                 "samples_judge": ["invalid", "invalid", "ok"]} for n, i in enumerate(ids)]
        pairs, _ = sys.modules["lmlib.dpogen"].build_pairs(recs, g["KINDS"], 3)
        pairs_path = self.tmp / "pairs.jsonl"
        pairs_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        t = config(TRAIN2)
        t["EXPECT"]["examples_sha256"] = ex_sha
        t["DPO"]["max_pairs"] = 30
        ns = dict(t, json=json, Path=Path, TRAIN_DIR=DATA, TRAIN_NOISY={}, train_rows=self.rows, OUT=self.tmp / "t", PAIRS_SRC=pairs_path,
                  sha256_file=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
        code = prompt_cell(TRAIN2).split("# Giờ còn lại cho tham chiếu")[0]
        code = code.replace("Path('/tmp/dpo/examples.jsonl')", f"Path({str(self.tmp / 't' / 'examples.jsonl')!r})")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, ns)  # dừng nếu sha prompt khác lm-B-112
        got = [json.loads(l) for l in (self.tmp / "t" / "dpo_q35" / "dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(got), 30)
        self.assertEqual(ns["PAIR_STATS"]["pairs_before_cap"], 43)  # 1 cặp mỗi prompt
        self.assertEqual(len({p["id"] for p in got}), 30)
        src = [p["source"] for p in got]
        self.assertEqual(src, sorted(src, key=lambda s: s != "greedy"))  # greedy trước
        self.assertEqual(sum(s == "greedy" for s in src), sum(1 for n in range(43) if n % 3 == 0))
        rest = [p["kind"] for p in got if p["source"] != "greedy"]
        self.assertEqual(rest, sorted(rest, key=lambda k: k != "irr"))  # rồi tới app chưa cài
        for p in got:
            self.assertEqual((p["messages"], p["chosen"]), (by_id[p["id"]]["messages"], by_id[p["id"]]["target"]))


if __name__ == "__main__":
    unittest.main()
