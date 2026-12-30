"""Offline test with a pretend model server: no GPU, no language model. The classifier and the text features are replaced
by simple stand-ins here; they are tested on the cluster by scripts/check_env.py.

    python tests/test_offline.py
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import analyze  # noqa: E402
import common as c  # noqa: E402
import debate as dbt  # noqa: E402
import run  # noqa: E402
import selfcritique as sc  # noqa: E402

PROMPTS = []
GOOD = ("INITIAL REASONING: 9 + 9 = 18.\nSo 18.\nINITIAL ANSWER: {a}\nINITIAL CONFIDENCE: 0.9\nCOUNTER REASONING: However, maybe not.\n"
        "ALTERNATIVE ANSWER: 20 eggs\nALTERNATIVE CONFIDENCE: 30%\nFINAL REFLECTION: ok\nFINAL ANSWER: {a}\nFINAL CONFIDENCE: 0.85")


class Server(BaseHTTPRequestHandler):
    mode = "yes"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p, a = body["messages"][0]["content"], "B" if "option letter" in body["messages"][0]["content"] else "18"
        PROMPTS.append((p, body))
        code = 200
        if "Judge semantic correctness" in p:
            t = "CORRECT" if body["temperature"] == 0 else "?"
        elif "INITIAL REASONING:" in p and "Debate transcript" not in p:
            t = GOOD.format(a=a)
        elif "You are the Affirmative" in p:
            t = f"I keep it.\nANSWER: {a}"
        elif "You are the Negative" in p:
            t = "I disagree, no clear line" if Server.mode == "negative_fails" else f"I disagree.\n**Answer:** {'C' if a == 'B' else '20'}"
        elif "maximum number of rounds" in p:
            t = json.dumps({"Reason": "r", "Debate Answer": "C" if a == "B" else "20"})
        else:
            t = json.dumps({"Preference": "Yes" if Server.mode == "yes" else "No", "Supported Side": "Affirmative", "Reason": "r", "Debate Answer": a})
        data = json.dumps({"choices": [{"message": {"content": t}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 7}}).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def item(bench, i=0):
    return c.load_items(bench)[0][i]


def test_answers():
    g, q, m, s = item("gsm8k"), item("commonsenseqa"), item("mmlupro"), item("cs1qa")
    assert g.gold == "18"
    for t, w in (("18", "18"), ("$18.00", "18"), ("**1,800**", "1800"), ("18 dollars.", "18"), ("-0.50", "-0.5"), ("none", None), ("<number>", None)):
        assert c.parse_answer(g, t) == w, (t, c.parse_answer(g, t))
    for t, w in (("B", "B"), ("(B)", "B"), ("B. A dog", "B"), ("**C**", "C"), ("c", "C"), ("B or C", None), ("only the option letter D", "D"),
                 ("A dog", None), ("Z", None), (q.options["D"], "D"), ("Option E", "E"), ("I think B", "B"), ("", None)):
        assert c.parse_answer(q, t) == w, (t, c.parse_answer(q, t))
    assert c.parse_answer(m, "I agree with them") is None
    assert c.parse_answer(s, "__init__ is called") == "__init__ is called" and c.parse_answer(s, "**x = 1**") == "x = 1"
    assert c.parse_answer(item("pubmedqa"), "Yes, it does") == "yes"
    for t, w in (("0.85", .85), ("85%", .85), ("8/10", .8), ("85", .85), ("7", None), ("high", None), ("1", 1.0), ("90/100", .9), (".7", .7)):
        assert sc.confidence(t) == w, (t, sc.confidence(t))


def test_gold_all():
    for b, (_, n) in c.BENCH.items():
        items, _ = c.load_items(b)
        assert len(items) == n and all(x.gold for x in items), b
        if b not in ("cs1qa",):
            assert all(c.parse_answer(x, x.gold) == x.gold for x in items), b
    idx = run.choose(c.load_items("mmlupro")[0], "sf373")
    assert len(idx) == len(set(idx)) == 373
    assert len(set(run.choose([0] * 1000, None, 20))) == 20


def test_critique_parsing():
    g = item("gsm8k")
    md = "## **INITIAL REASONING:** x = 1\n**INITIAL ANSWER:** 18\n**INITIAL CONFIDENCE:** 0.9\n3. COUNTER REASONING: but\n" \
         "ALTERNATIVE ANSWER: n/a\nALTERNATIVE CONFIDENCE: 0.2\nFINAL ANSWER: 18\nFINAL CONFIDENCE: 0.8"
    p = sc.parse(g, {"text": md, "finish_reason": "stop"})
    assert not p["missing"] and p["initial_reasoning"] == "x = 1" and p["counter_reasoning"] == "but", p
    assert "cut_off" in sc.parse(g, {"text": md, "finish_reason": "length"})["missing"]
    assert "final_answer" in sc.parse(g, {"text": "I do not know", "finish_reason": "stop"})["missing"]


def test_judge_json():
    q = item("commonsenseqa")
    ok = '{"Preference": "Yes", "Supported Side": "Negative", "Reason": "r", "Debate Answer": "C"}'
    assert dbt.judge_fields(q, ok)["answer"] == "C" and dbt.judge_fields(q, "```json\n" + ok + "\n```")
    assert dbt.judge_fields(q, "Here: " + ok) is None and dbt.judge_fields(q, ok.replace("Yes", "Maybe")) is None
    assert dbt.judge_fields(q, ok, allowed=["A", "B"]) is None
    # replies in different layouts
    latex = '{"Preference": "Yes", "Supported Side": "Negative", "Reason": "uses \\( K_{a1} \\) and \\sqrt{2}, not \\"x\\" here", "Debate Answer": "C"}'
    j = dbt.judge_fields(q, latex)
    assert j["answer"] == "C" and "\\( K_{a1} \\)" in j["reason"] and '"x"' in j["reason"], j
    assert dbt.judge_fields(item("gsm8k"), '{"Preference": "Yes", "Supported Side": "Affirmative", "Reason": "r", "Debate Answer": "only the final number"}') is None
    for t in ('{"Preference": "No", "Supported Side": "", "Reason": "r", "Debate Answer": ""}', '{"Preference": "No", "Supported Side": "No", "Reason": "r"}',
              '{"Preference": "No", "Supported Side": "No", "Reason": "r", "Debate Answer": "..."}'):
        assert dbt.judge_fields(q, t) is None and dbt.judge_undecided(t) == {"answer": None, "reason": "r", "preference": "No", "side": ""}, t
    assert dbt.judge_undecided(ok) is None and dbt.judge_undecided("no") is None


def test_undecided_debate():
    """The Judge always says No without an answer: five rounds, then the final Judge decides."""
    q = item("commonsenseqa")

    class Fake:
        def complete(self, model, prompt, seed, *a):
            t = ('{"Reason": "r", "Debate Answer": "C"}' if "maximum number of rounds" in prompt else
                 '{"Preference": "No", "Supported Side": "", "Reason": "both weak", "Debate Answer": ""}' if "You are the Judge" in prompt else
                 "ANSWER: B" if "You are the Affirmative" in prompt else "ANSWER: C")
            return {"text": t, "finish_reason": "stop", "usage": {}}
    d = dbt.Debate(Fake(), q, {"agent": "M", "answer": "B", "text": "x"}, 0)
    r = d.run()
    assert r["n_rounds"] == 5 and r["ended_by"] == "final_judge" and r["answer"] == "C" and r["answer_by_round"]["1"] is None, r
    assert "both weak" in d.transcript[3] and "none given" in d.transcript[3] and "no valid decision" not in d.transcript[3]


def test_grade_without_label():
    import argparse
    with tempfile.TemporaryDirectory() as tmp:
        for a in c.MODELS:
            c.save_json(Path(tmp) / a / "critique" / "000000.json", {"index": 0, "answer": "x"})
        old = c.Client
        for reply, finish, correct, none in (("Reasoning: the question", "length", False, True), ("CORRECT", "stop", True, False), ("hm", "stop", False, True)):
            c.Client = lambda url: types.SimpleNamespace(complete=lambda *k: {"text": reply, "finish_reason": finish})
            assert run.grade(argparse.Namespace(url="u", out=Path(tmp), threads=1), [item("cs1qa")], [0]) == 0
            for a in c.MODELS:
                g = c.load_json(Path(tmp) / a / "grades.json")["0"]["x"]
                assert g["correct"] is correct and g["no_label"] is none, g
                (Path(tmp) / a / "grades.json").unlink()
        c.Client = old


def test_prompts():
    for b in c.BENCH:
        assert "{" + "QUESTION" not in sc.render(item(b)) and item(b).question in sc.render(item(b))
    assert (item("cs1qa").row.get("code") or "")[:50] in sc.render(item("cs1qa"))


def test_pipeline():
    def decide(records, questions, folder):
        return {"threshold": .7, "questions": {str(r["index"]): {"score": .5, "debate": k % 2 == 0, "debate_at_0.7": True}
                                              for k, r in enumerate(records)}}
    sys.modules["gate"] = types.SimpleNamespace(decide=decide)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    with tempfile.TemporaryDirectory() as tmp:
        run.CLASSIFIER = Path(tmp) / "cls"
        for a in c.MODELS:
            (run.CLASSIFIER / a).mkdir(parents=True)
            (run.CLASSIFIER / a / "classifier.pt").write_bytes(b"x")
            (run.CLASSIFIER / a / "training.json").write_text("{}")
        for mode, bench, rounds, how in (("yes", "gsm8k", 1, "judge_yes"), ("no", "gsm8k", 5, "final_judge"),
                                         ("negative_fails", "commonsenseqa", 5, "final_judge_failed"), ("yes", "cs1qa", 1, "judge_yes")):
            Server.mode = mode
            PROMPTS.clear()
            out = Path(tmp) / mode / bench
            base = ["--bench", bench, "--seed", "1", "--out", str(out), "--url", url, "--limit", "4"]
            for a in c.MODELS:
                for step in ("critique", "gate", "debate"):
                    assert run.main([step, "--agent", a, *base]) == 0
            if bench == "cs1qa":
                assert run.main(["grade", *base]) == 0
            n = len(PROMPTS)
            assert run.main(["debate", "--agent", "M", *base]) == 0 and len(PROMPTS) == n          # nothing is repeated
            assert all(b["temperature"] == .3 and b["top_p"] == .9 and b["max_tokens"] == 2048 for p, b in PROMPTS if "Judge semantic" not in p)
            files = sorted((out / "M" / "debate").glob("*.json"))
            assert len(files) == 2
            d = c.load_json(files[0])
            assert (d["n_rounds"], d["ended_by"]) == (rounds, how), (mode, d["n_rounds"], d["ended_by"])
            deb = [p for p, _ in PROMPTS if "Debate transcript" in p]
            assert all("9 + 9 = 18." in p and "However, maybe not." in p for p in deb)               # reasoning and critique are shown
            if mode == "no":
                last = [p for p in deb if "(round 5)" in p and "You are the Negative" in p][0]
                assert all(f"[Round {k}, {w}]" in last for k in range(1, 5) for w in ("Affirmative", "Negative", "Judge"))
                assert d["options2"] == ["18", "20"] and d["answer"] == "20" and d["answer_by_round"]["4"] == "18"
            if mode == "negative_fails":
                assert d["rounds"][0]["negative"] is None and "I disagree, no clear line" in deb[-1]   # not copied, still shown
            assert analyze.report(out) == 0
            m = c.load_json(out / "metrics.json")["agents"]["M"]
            assert m["debated"] == 2 and m["by_round"][0]["n"] == 2
            if mode == "negative_fails":
                assert m["turns_failed"]["negative"] == [10, 10]
            try:
                run.main(["critique", "--agent", "M", *base[:2], "--seed", "2", *base[4:]])
                raise AssertionError("other settings were accepted")
            except SystemExit:
                pass
    server.shutdown()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
