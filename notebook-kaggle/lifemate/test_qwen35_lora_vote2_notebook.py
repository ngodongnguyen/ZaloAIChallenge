"""CPU checks for lm-B-120: lm-B-116 lora-vote + ground_xref (logprob tie-break / 6 votes built in, off) (no model download)."""
import ast
import json
import sys
import types
import unittest
from pathlib import Path

import test_qwen35_lora_vote_notebook as base

ROOT = Path(__file__).parent
NB = ROOT / "agent-qwen35-lora-vote2/lifemate_qwen35_lora_vote2.ipynb"
OLD = base.NB
sys.dont_write_bytecode = True


def main_cell():
    return next(s for s in base.sources(NB) if "def to_vllm_lora" in s)


class LoraVote2NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mods = base.import_libs(NB, "lvote2lib", ("common.py", "data.py", "llm.py", "agent.py"))
        cls.agent, cls.llm = mods["agent"], mods["llm"]
        cls.rows = [json.loads(l) for l in (base.TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.catalog = cls.agent.Catalog(json.loads((base.TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8")))

    def test_every_code_cell_parses(self):
        for s in base.sources(NB):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_agent_llm_differ_from_116(self):
        new, old = base.libs(NB), base.libs(OLD)
        self.assertEqual(set(new), set(old))
        self.assertEqual({k: v for k, v in new.items() if k not in (base.AGENT, base.LLM)},
                         {k: v for k, v in old.items() if k not in (base.AGENT, base.LLM)})
        removed = {k: set(old[k].splitlines()) - set(new[k].splitlines()) for k in (base.AGENT, base.LLM)}
        self.assertEqual(removed[base.AGENT], {
            "def pick_vote(cands: list) -> tuple:",
            '    """cands[0] is greedy. Returns (chosen GenOut, overrode greedy?). Most votes wins; ties keep greedy."""',
            "                o, overrode = pick_vote(g)"})
        self.assertEqual(removed[base.LLM], {
            "                 loras: list | None = None, max_lora_rank: int = 16, **_):",
            '                                 "length" if r.outputs[0].finish_reason == "length" else "stop") for r in res[j * k:(j + 1) * k]]'})

    def test_config_is_116_plus_two_switches(self):
        a, b = base.config(NB), base.config(OLD)
        new_keys = ("ground_xref", "vote_tiebreak", "vote_alt")
        self.assertEqual({k: v for k, v in a["CONFIG"]["agent"].items() if k not in new_keys}, b["CONFIG"]["agent"])
        self.assertEqual(tuple(a["CONFIG"]["agent"][k] for k in new_keys), (True, "first", "off"))  # only ground_xref on
        self.assertEqual({k: v for k, v in a["CONFIG"]["llm"].items() if k != "vote_logprobs"}, b["CONFIG"]["llm"])
        self.assertFalse(a["CONFIG"]["llm"]["vote_logprobs"])
        skip = {"agent", "llm", "experiment", "parent_run", "out_dir", "notes"}
        self.assertEqual({k: v for k, v in a["CONFIG"].items() if k not in skip}, {k: v for k, v in b["CONFIG"].items() if k not in skip})
        for key in ("EXPECT", "ADAPTERS", "GATE"):
            self.assertEqual(a[key], b[key], key)
        d = self.agent.AgentConfig()
        self.assertEqual((d.ground_xref, d.vote_tiebreak, d.vote_alt), (False, "first", "off"))

    def test_kaggle_metadata(self):
        self.assertEqual(base.load(NB)["metadata"]["kaggle"], base.load(OLD)["metadata"]["kaggle"])
        meta = json.loads((NB.parent / "kernel-metadata.json").read_text())
        old = json.loads((OLD.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"].split("/")[1], meta["code_file"], meta["enable_internet"]), ("lifemate-qwen35-lora-vote2", NB.name, True))
        self.assertEqual(meta["kernel_sources"], old["kernel_sources"])

    def g(self, text, lp=None, finish="stop"):
        return self.llm.GenOut(text, 100, 10, finish, lp)

    def test_pick_vote_tiebreak(self):
        A, B, C = ('{"name": "app.%s", "arguments": {}}' % x for x in "abc")
        pv = self.agent.pick_vote
        # majority unchanged by logprob
        self.assertEqual(pv([self.g(A, -0.1), self.g(B, -2.0), self.g(B, -3.0)], "logprob")[0].text, B)
        # 3-way tie: first rule keeps 107, logprob takes the most confident
        cands = [self.g(A, -0.9), self.g(B, -0.2), self.g(C, -0.5)]
        self.assertEqual(pv(cands)[0].text, A)
        self.assertEqual(pv(cands, "logprob"), (cands[1], True))
        # no logprob anywhere -> greedy, as before
        self.assertEqual(pv([self.g(A), self.g(B), self.g(C)], "logprob")[0].text, A)
        # unreadable candidates never win
        self.assertEqual(pv([self.g(A, -0.9), self.g("xx", -0.01), self.g(C, -0.5)], "logprob")[0].text, C)
        # too_long greedy -> greedy
        self.assertEqual(pv([self.g("", None, "too_long"), self.g(B, -0.1)], "logprob")[0].finish, "too_long")

    def test_mean_logprob(self):
        ml = self.llm._mean_logprob
        self.assertAlmostEqual(ml(types.SimpleNamespace(token_ids=[1, 2], cumulative_logprob=-1.0, logprobs=None)), -0.5)
        lp = [{1: types.SimpleNamespace(logprob=-0.2)}, {2: types.SimpleNamespace(logprob=-0.4)}]
        self.assertAlmostEqual(ml(types.SimpleNamespace(token_ids=[1, 2], cumulative_logprob=None, logprobs=lp)), -0.3)
        self.assertIsNone(ml(types.SimpleNamespace(token_ids=[1], cumulative_logprob=None, logprobs=None)))
        self.assertIsNone(ml(types.SimpleNamespace(token_ids=[], cumulative_logprob=0.0, logprobs=None)))

    def test_vllm_generate_loras_requests_logprobs(self):
        seen = {}

        class SP:
            def __init__(self, **kw):
                seen.setdefault("sp", []).append(kw)

        class Out:
            def __init__(self, text):
                self.text, self.token_ids, self.finish_reason, self.cumulative_logprob = text, [1, 2], "stop", -len(text) / 10

        class Fake:
            def __init__(self, **kw):
                pass

            def get_tokenizer(self):
                return lambda p, add_special_tokens=False: {"input_ids": p.split()}

            def generate(self, prompts, sp, use_tqdm=False, lora_request=None):
                names = lora_request if isinstance(lora_request, list) else [lora_request] * len(prompts)
                return [types.SimpleNamespace(outputs=[Out(f"{p}|{lr.lora_name}")]) for p, lr in zip(prompts, names)]

        class LR:
            def __init__(self, name, i, path):
                self.lora_name = name

        mods = {"vllm": types.SimpleNamespace(LLM=Fake, SamplingParams=SP), "vllm.lora": types.ModuleType("vllm.lora"),
                "vllm.lora.request": types.SimpleNamespace(LoRARequest=LR)}
        old = {k: sys.modules.get(k) for k in mods}
        sys.modules.update(mods)
        try:
            m = self.llm.VLLM(model="m", max_model_len=40, loras=["/a", "/b", "/c"], vote_logprobs=True)
            m.render = lambda conv: conv[0]["content"]
            out = m.generate_loras([[{"content": "p1"}]], 8)
            self.assertEqual(seen["sp"][-1]["logprobs"], 0)
            self.assertEqual([round(o.logprob, 3) for o in out[0]], [-0.4, -0.4, -0.4])
            m.generate([[{"content": "p1"}]], 8)
            self.assertNotIn("logprobs", seen["sp"][-1])  # gate / single-LoRA path unchanged
            m2 = self.llm.VLLM(model="m", max_model_len=40, loras=["/a"])
            m2.render = m.render
            m2.generate_loras([[{"content": "p1"}]], 8)
            self.assertNotIn("logprobs", seen["sp"][-1])
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_tie_counters_and_ground_xref_in_loop(self):
        row = next(r for r in self.rows if not r.get("history"))
        A, B, C = ('{"name": "app.%s", "arguments": {}}' % x for x in "abc")
        test = self

        class LLM(self.llm.BaseLLM):
            def generate_loras(self, convs, max_tokens):
                return [[test.g('{"done": true}', -0.1)] * 3 if "đã gọi" in c[-1]["content"]
                        else [test.g(A, -0.9), test.g(B, -0.2), test.g(C, -0.5)] for c in convs]

        e = self.agent.Episode(row, row["audio_text"], base.FakeEnv(), 0.0)
        self.agent.run_episodes([e], LLM(), self.catalog, {},
                                self.agent.AgentConfig(vote_loras=True, vote_tiebreak="logprob", sample_budget_s=1e9))
        self.assertEqual([s["name"] for s in e.steps if s["kind"] == "call"], ["app.b"])
        self.assertEqual((e.guards.get("vote_tie"), e.guards.get("vote_tiebreak"), e.guards.get("vote_override")), (1, 1, 1))

    def test_whisper_only_strips_dual_tail(self):
        dualtext = base.import_libs(NB, "lvote2dual", ("dualtext.py",))["dualtext"]
        wo = self.agent.whisper_only
        for w, g in (("Gửi 50 nghìn cho mẹ.", "GỬI NĂM MƯƠI NGHÌN CHO MẸ"), ("Bật đèn phòng khách", "BẬT ĐÈN PHÒNG KHÁT"), ("", "")):
            self.assertEqual(wo(dualtext.dual(w, g)), w)
        self.assertIn("[ASR 2: ", dualtext.dual("Bật đèn phòng khách", "BẬT ĐÈN PHÒNG KHÁT"))
        self.assertEqual(wo("không có tail"), "không có tail")

    def _alt_llm(self, first, second):
        test = self

        class LLM(self.llm.BaseLLM):
            def __init__(self):
                self.prompts = []

            def generate_loras(self, convs, max_tokens):
                out = []
                for c in convs:
                    text = " ".join(m["content"] for m in c)
                    self.prompts.append("[ASR 2" in text)
                    if "đã gọi" in c[-1]["content"]:
                        out.append([test.g('{"done": true}', -0.1)] * 3)
                    else:
                        out.append([test.g(x, lp) for x, lp in (first if "[ASR 2" in text else second)])
                return out
        return LLM()

    def _run_alt(self, llm, request, mode):
        row = next(r for r in self.rows if not r.get("history"))
        e = self.agent.Episode(row, request, base.FakeEnv(), 0.0)
        self.agent.run_episodes([e], llm, self.catalog, {}, self.agent.AgentConfig(
            vote_loras=True, vote_tiebreak="logprob", vote_alt=mode, sample_budget_s=1e9))
        return e

    def test_six_votes_on_disagreement(self):
        A, B, C, D = ('{"name": "app.%s", "arguments": {}}' % x for x in "abcd")
        dual = "gửi tiền cho mẹ [ASR 2: gửi tiền cho mợ]"
        # dual prompt: 3 different answers (A would win the logprob tie); Whisper prompt: B, B, D -> B has 3/6 votes
        llm = self._alt_llm([(A, -0.1), (B, -0.9), (C, -0.8)], [(B, -0.5), (B, -0.6), (D, -0.05)])
        e = self._run_alt(llm, dual, "disagree")
        self.assertEqual([s["name"] for s in e.steps if s["kind"] == "call"], ["app.b"])
        self.assertEqual(e.guards.get("vote_alt"), 1)
        self.assertEqual(llm.prompts[:2], [True, False])  # second call is the Whisper-only prompt
        # unanimous first answers -> no second transcript
        llm = self._alt_llm([(A, -0.1)] * 3, [(B, -0.1)] * 3)
        e = self._run_alt(llm, dual, "disagree")
        self.assertEqual(([s["name"] for s in e.steps if s["kind"] == "call"], e.guards.get("vote_alt")), (["app.a"], None))
        # "always": unanimous first answers still get 3 more votes; 3-3 tie -> best logprob
        llm = self._alt_llm([(A, -0.4)] * 3, [(B, -0.1)] * 3)
        e = self._run_alt(llm, dual, "always")  # both steps (call, then done) get the second transcript
        self.assertEqual(([s["name"] for s in e.steps if s["kind"] == "call"], e.guards.get("vote_alt")), (["app.b"], 2))
        # no [ASR 2] anywhere -> both prompts identical -> no extra generation
        three = [(A, -0.9), (B, -0.2), (C, -0.5)]
        llm = self._alt_llm(three, three)
        e = self._run_alt(llm, "gửi tiền cho mẹ", "always")
        self.assertEqual(([s["name"] for s in e.steps if s["kind"] == "call"], e.guards.get("vote_alt")), (["app.b"], None))
        self.assertEqual(len(llm.prompts), 2)  # one generate_loras per step (call, done), no second transcript

    def test_ground_xref_refuses_unseen_id(self):
        # a train write tool with an x-ref param, ID never seen in any tool result -> guard refuses before env.call
        name, prop = next((n, p) for n, t in self.catalog.tools.items() if t.get("kind") == "write"
                          for p, spec in ((t.get("parameters") or {}).get("properties") or {}).items() if spec.get("x-ref"))
        row = next(r for r in self.rows if not r.get("history"))
        bad = json.dumps({"name": name, "arguments": {prop: "zz_never_seen_999"}})
        test = self

        class LLM(self.llm.BaseLLM):
            def generate_loras(self, convs, max_tokens):
                return [[test.g(bad, -0.1)] * 3 for _ in convs]

        e = self.agent.Episode(row, row["audio_text"], base.FakeEnv(), 0.0)
        self.agent.run_episodes([e], LLM(), self.catalog, {},
                                self.agent.AgentConfig(vote_loras=True, ground_xref=True, max_guard=3, sample_budget_s=1e9))
        self.assertEqual(e.guards.get("ground_xref"), 3)  # refused max_guard times, then falls back to the plain behaviour

    def test_gate_has_no_ground_xref_and_counts_guards(self):
        s = main_cell()
        self.assertLess(s.index("run_agent('gate'"), s.index("run_agent('public'"))
        self.assertIn("{'vote_loras': False, 'ground_xref': False}", s)
        self.assertIn("if agree < GATE['min_agree']:", s)
        self.assertIn("k.startswith('vote_') or k == 'ground_xref'", s)


if __name__ == "__main__":
    unittest.main()
