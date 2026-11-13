"""CPU checks for lm-B-116: per-step vote between the 107, 101 and 096 LoRAs on one base model (vLLM multi-LoRA).

The LoRA conversion test needs torch + safetensors (skipped otherwise)."""
import ast
import contextlib
import importlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NB = ROOT / "agent-qwen35-lora-vote/lifemate_qwen35_lora_vote.ipynb"
EXPO = ROOT / "agent-qwen35-expo/lifemate_qwen35_expo.ipynb"
VOTE = ROOT / "agent-qwen35-vote-dev/lifemate_qwen35_vote_dev.ipynb"
TRAIN = ROOT.parent.parent / "dataset/lifemate/train+public_test/train"
AGENT = "%%writefile /kaggle/working/lib/lmlib/agent.py"
LLM = "%%writefile /kaggle/working/lib/lmlib/llm.py"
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


def import_libs(path, pkg_name, names):
    d = tempfile.mkdtemp()
    pkg = Path(d) / pkg_name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for head, body in libs(path).items():
        name = Path(head.split()[1]).name
        if name in names:
            (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
    sys.path.insert(0, d)
    return {n[:-3]: importlib.import_module(f"{pkg_name}.{n[:-3]}") for n in names}


def main_cell():
    return next(s for s in sources(NB) if "def to_vllm_lora" in s)


class FakeEnv:
    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        return {"ok": True}


class LoraVoteNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mods = import_libs(NB, "lvotelib", ("common.py", "data.py", "llm.py", "agent.py"))
        cls.agent, cls.llm = mods["agent"], mods["llm"]
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.catalog = cls.agent.Catalog(json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8")))

    def test_every_code_cell_parses(self):
        for s in sources(NB):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_libs_are_expo_except_agent_llm(self):
        new, old, vote = libs(NB), libs(EXPO), libs(VOTE)
        skip = {AGENT, LLM, "%%writefile /kaggle/working/lib/lmlib/soup.py"}
        self.assertEqual({k: v for k, v in new.items() if k not in skip}, {k: v for k, v in old.items() if k not in skip})
        self.assertNotIn("%%writefile /kaggle/working/lib/lmlib/soup.py", new)
        # agent = lm-B-110 agent + the vote_loras switch only
        self.assertEqual(new[AGENT].replace("    vote_loras: bool = False", "").count("vote_loras"), 2)
        self.assertIn("generate_loras", new[LLM])
        removed = {k: set(vote[k].splitlines()) - set(new[k].splitlines()) for k in (AGENT, LLM)}
        self.assertEqual(removed[AGENT], {"        if cfg.vote_n > 0:",
                                          "            groups = llm.generate_many(convs, cfg.max_new_tokens, cfg.vote_n, cfg.vote_temperature, cfg.vote_top_p)"})
        self.assertEqual(removed[LLM], {"                 enable_chunked_prefill: bool | None = None, language_model_only: bool | None = None, **_):",
                                        "            res = self.llm.generate([prompts[i] for i in todo], sp, use_tqdm=False)"})

    def test_config_is_107_public_plus_vote(self):
        new, old = config(NB), config(EXPO)
        a, b = new["CONFIG"], old["CONFIG"]
        for key in ("agent", "llm"):
            self.assertEqual({k: v for k, v in a[key].items() if k not in ("vote_loras", "loras", "max_lora_rank")}, b[key], key)
        self.assertTrue(a["agent"]["vote_loras"])
        self.assertEqual((a["llm"]["loras"], a["llm"]["max_lora_rank"]), ([], 16))
        for key in ("fewshot", "asr_backend", "split", "seed", "mode", "expected_public_samples", "expected_public_audio"):
            self.assertEqual(a[key], b[key], key)
        self.assertEqual(new["EXPECT"]["dual_cache_sha256"], old["EXPECT"]["dual_cache_sha256"])
        self.assertEqual(list(new["ADAPTERS"]), ["107", "101", "096"])  # ties keep 107, as sub-vote v3
        self.assertEqual({k: v["sha256"] for k, v in new["ADAPTERS"].items()}, {k: v["sha256"] for k, v in old["ADAPTERS"].items()})
        self.assertEqual(new["GATE"], {"n": 40, "min_agree": 0.8})
        self.assertEqual(self.agent.AgentConfig().vote_loras, False)

    def test_kaggle_metadata(self):
        self.assertEqual(load(NB)["metadata"]["kaggle"], load(EXPO)["metadata"]["kaggle"])
        meta = json.loads((NB.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"], meta["code_file"], meta["enable_internet"]), ("kitnehi1211/lifemate-qwen35-lora-vote", NB.name, True))
        self.assertIn("kitnehi1211/lifemate-qwen35-dpo", meta["kernel_sources"])

    def g(self, text, n=10, finish="stop"):
        return self.llm.GenOut(text, 100, n, finish)

    def test_vote_loras_majority_wins(self):
        row = next(r for r in self.rows if not r.get("history"))
        A, B = '{"name": "app.a", "arguments": {"k": 1}}', '{"name": "app.b", "arguments": {"k": 2}}'
        test = self

        class LLM(self.llm.BaseLLM):
            def __init__(self, votes):
                self.votes, self.calls = votes, 0

            def generate(self, convs, max_tokens):
                return [test.g(A) for _ in convs]

            def generate_loras(self, convs, max_tokens):
                self.calls += 1  # after the first call the prompt lists it ("đã gọi"): every LoRA says done
                return [[test.g('{"done": true}')] * 3 if "đã gọi" in c[-1]["content"] else [test.g(x) for x in self.votes]
                        for c in convs]

        for votes, want, over in (([A, B, B], "app.b", 1), ([A, B, '{"name": "app.c", "arguments": {}}'], "app.a", 0)):
            llm = LLM(votes)
            e = self.agent.Episode(row, row["audio_text"], FakeEnv(), 0.0)
            self.agent.run_episodes([e], llm, self.catalog, {}, self.agent.AgentConfig(vote_loras=True, sample_budget_s=1e9))
            calls = [s["name"] for s in e.steps if s["kind"] == "call"]
            self.assertEqual((calls, e.finished), ([want], "done"), votes)
            self.assertEqual(e.guards.get("vote_override", 0), over)
            self.assertGreater(llm.calls, 0)

    def test_vllm_generate_loras_batches_every_lora(self):
        seen = {}

        class SP:
            def __init__(self, **kw):
                self.kw = kw

        class Out:
            def __init__(self, text):
                self.text, self.token_ids, self.finish_reason = text, [1, 2], "stop"

        class Fake:
            def __init__(self, **kw):
                seen["init"] = kw

            def get_tokenizer(self):
                return lambda p, add_special_tokens=False: {"input_ids": p.split()}

            def generate(self, prompts, sp, use_tqdm=False, lora_request=None):
                seen.setdefault("calls", []).append((list(prompts), lora_request))
                names = lora_request if isinstance(lora_request, list) else [lora_request] * len(prompts)
                return [types.SimpleNamespace(outputs=[Out(f"{p}|{lr.lora_name if lr else None}")]) for p, lr in zip(prompts, names)]

        class LR:
            def __init__(self, name, i, path):
                self.lora_name, self.lora_int_id, self.lora_path = name, i, path

        mods = {"vllm": types.SimpleNamespace(LLM=Fake, SamplingParams=SP), "vllm.lora": types.ModuleType("vllm.lora"),
                "vllm.lora.request": types.SimpleNamespace(LoRARequest=LR)}
        old = {k: sys.modules.get(k) for k in mods}
        sys.modules.update(mods)
        try:
            m = self.llm.VLLM(model="m", max_model_len=40, loras=["/l/107", "/l/101", "/l/096"], max_num_seqs=4)
            m.render = lambda conv: conv[0]["content"]
            self.assertEqual({k: seen["init"][k] for k in ("enable_lora", "max_loras", "max_cpu_loras", "max_lora_rank", "max_num_seqs")},
                             {"enable_lora": True, "max_loras": 3, "max_cpu_loras": 3, "max_lora_rank": 16, "max_num_seqs": 4})
            convs = [[{"content": "p1"}], [{"content": " ".join(["x"] * 39)}], [{"content": "p3"}]]
            out = m.generate_loras(convs, 8)
            self.assertEqual([[o.text for o in g] for g in out],
                             [["p1|lora0", "p1|lora1", "p1|lora2"], [""], ["p3|lora0", "p3|lora1", "p3|lora2"]])
            self.assertEqual(out[1][0].finish, "too_long")
            self.assertEqual([o.text for o in m.generate(convs, 8)], ["p1|lora0", "", "p3|lora0"])  # primary LoRA = 107
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_gate_runs_before_public_and_stops(self):
        s = main_cell()
        self.assertLess(s.index("run_agent('gate'"), s.index("run_agent('public'"))
        self.assertIn("{'vote_loras': False}", s)
        self.assertIn("if agree < GATE['min_agree']:", s)
        self.assertIn("'base_model.model.model.language_model.layers.'", s)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch + safetensors")
    def test_to_vllm_lora_renames_keys(self):
        import torch
        from safetensors.torch import load_file
        tree = ast.parse(main_cell())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "to_vllm_lora")
        ns = {"torch": torch, "json": json, "Path": Path, "CONFIG": {"llm": {"max_lora_rank": 16}}, "Q35_LOCAL": "/q35",
              "PEFT_PREFIX": "base_model.model.model.layers."}
        exec("from safetensors.torch import save_file\n" + ast.unparse(fn), ns)
        d = Path(tempfile.mkdtemp())
        ck, dst = d / "ck", d / "out"
        ck.mkdir()
        state = {"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": torch.zeros(16, 8),
                 "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": torch.zeros(8, 16)}
        torch.save(state, ck / "adapter_state.pt")
        (ck / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]}))
        info = ns["to_vllm_lora"](ck, dst)
        self.assertEqual(info["modules"], ["q_proj"])
        self.assertEqual(sorted(load_file(str(dst / "adapter_model.safetensors"))),
                         ["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight",
                          "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"])


if __name__ == "__main__":
    unittest.main()
