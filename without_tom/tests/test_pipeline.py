"""Offline checks of MMAD-ToM without Theory of Mind (no models, no GPU):
1. Mock run of all four benchmarks: every record complete; round plan R1/R3/R5 peer rounds, R2/R4 area-chair rounds
   (own state + guidance, no peers); no Theory-of-Mind step in any prompt (no PeerToM, no ChairToM, no ANALYSIS);
   the after-area-chair note only in R3 and R5; the R4 guidance prompt shows the R2 guidance, the R2 prompt does not.
2. Area-chair rule in every record: agreed 2/2, else 2 of 3, else the latest solve.
3. If ../mmad_tom is present: every prompt equals the MMAD-ToM prompt without its Theory-of-Mind parts
   (prompts/README.md); the Phase 0, solve, area-chair-round and system prompts are byte-identical.
4. --reuse-s0: S0 copied from a (mock) MMAD-ToM run is identical to that run's S0, no S0 call is made, and a question
   missing from that run is refused.
5. CS1QA run in the stage groups of the Slurm job (reviewers / judge in turn) gives the same records as one run.
6. code/analyze.py gives exactly Acc, DR and RR (Eq. 6-8 of the paper) for R0-R5, recomputed literally from the records.

    python3 tests/test_pipeline.py
"""
import importlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REF = REPO.parent / "mmad_tom"
BENCH = ["gsm8k", "commonsenseqa", "cs1qa", "mmlupro"]
DATA = {"gsm8k": "gsm8k_test.json", "commonsenseqa": "commonsenseqa_validation.json",
        "cs1qa": "cs1qa_test_cleaned.jsonl", "mmlupro": "mmlupro_test.json"}
N = 20
NOTE = "Since the previous peer round, every agent has received guidance from the area chair."
TOM_WORDS = ("theory-of-mind", "theory of mind", "analysis:", "model why", "what they assume")


def run(b, out, *extra, root=REPO, check=True):
    """Run one benchmark of the pipeline with the mock models."""
    return subprocess.run([sys.executable, str(root / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N),
                           "--out-dir", str(out), *extra], check=check, capture_output=True, text=True)


def records(d):
    """All records of a run, in question order."""
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in (d / "records").glob("*.json")), key=lambda r: r["index"])


def run_mock(tmp: Path):
    """Run the pipeline with the mock models and check every record."""
    for b in BENCH:
        run(b, tmp / b, "--log-prompts")
        recs = records(tmp / b)
        assert len(recs) == N and all(r["complete"] for r in recs), b
        questions = {r["qid"]: r["question"] for r in recs}
        for f in (tmp / b / "prompt_log").glob("*.json"):
            stage = f.name.split("__")[1]
            text = "\n".join(m["content"] for m in json.loads(f.read_text(encoding="utf-8")))
            q = questions[f.name.split("__")[0]]
            low = text.replace(q, "").replace(q.split("\n\n")[0], "").lower()
            assert not any(w in low for w in ("tutor", "teacher", "student", "final round")), f
            assert not any(w in low for w in TOM_WORDS), (f, [w for w in TOM_WORDS if w in low])
            if stage in ("score", "AC0c"):
                continue
            assert ("=== Peer Agents' Answers" in text) == (stage in ("S1", "S3", "S5")), f
            assert (NOTE in text) == (stage in ("S3", "S5")), f
            assert ("=== Area Chair Guidance ===" in text) == (stage in ("S2", "S4")), f
            if stage in ("S2", "S4"):
                assert "--- Agent" not in text and "Confidence:" in text, f
            if stage in ("AC2", "AC4"):
                assert ("Your Guidance in the Previous Area-Chair Round" in text) == (stage == "AC4"), f
                assert text.count("--- Reviewer ") == 3, f
        single = 0
        for r in recs:
            for g, st in (("AC2", "S2"), ("AC4", "S4")):
                e = r["area_chair"][g]
                assert all(e["guidance"][k] for k in "MPQ") and not any(e["tom"].values()), (r["qid"], g)
                single += len(e["single_reviewer_calls"])
                for k in "MPQ":
                    sent = json.loads((tmp / b / "prompt_log" / f"{r['qid']}__{st}__{k}.json").read_text(encoding="utf-8"))
                    assert e["guidance"][k].strip() in sent[-1]["content"], (r["qid"], st, k)
        assert single > 0, b
        print(f"  ok mock run {b}: {N} questions, P/AC/P/AC/P round plan, no ToM step in any prompt, notes only in R3/R5, "
              f"every reviewer got area-chair guidance ({single} one-reviewer calls)")


def check_rule(tmp: Path):
    """Check the area chair's adopted solution in every record."""
    for b in BENCH:
        if b == "cs1qa":
            continue
        for r in records(tmp / b):
            ac = r["area_chair"]["AC0"]
            a = [s["answer"] for s in ac["solves"]]
            same = lambda x, y: x is not None and y is not None and (
                abs(float(x) - float(y)) < 1e-9 if b == "gsm8k" else x.upper() == y.upper())
            if same(a[0], a[1]):
                assert (ac["status"], ac["adopted_solve"], len(a)) == ("agreed_2of2", 1, 2), r["qid"]
            else:
                assert len(a) == 3, r["qid"]
                want = ("agreed_2of3", 1) if same(a[2], a[0]) else ("agreed_2of3", 2) if same(a[2], a[1]) else ("fallback", 3)
                assert (ac["status"], ac["adopted_solve"]) == want, r["qid"]
        print(f"  ok {b}: area-chair solution = agreed 2/2, else 2 of 3, else the latest solve")


def load_prompts(root: Path):
    """Load the prompt builders of another folder."""
    for k in [k for k in sys.modules if k.split(".")[0] in ["mmad"] + BENCH]:
        del sys.modules[k]
    sys.path.insert(0, str(root / "code"))
    P = importlib.import_module("mmad.prompts")
    tasks = {b: importlib.import_module(f"{b}.task") for b in BENCH}
    sys.path.pop(0)
    return P, tasks


# the Theory-of-Mind parts of the MMAD-ToM prompts and their replacements (prompts/README.md)
PEER_EDITS = [("Theory-of-Mind Analysis — work through these steps before answering:\n"
               "1. Restate your own prior answer and reasoning in one sentence.\n"
               "2. For each peer, model WHY they reached their answer — infer the belief or inference process behind it from their stated reasoning, not just what they answered.\n"
               "3. For each peer, state what they assume and where their reasoning may fail.\n"
               "4. Note each peer's stated confidence separately from their reasoning. Confidence is not evidence about the problem and is not a substitute for reasoning.\n"
               "5. Judge whether any peer's reasoning identifies a real, concrete flaw in your own reasoning, or is simply a different answer with no stronger justification than yours.\n"
               "6. Draft a candidate answer.\n\n"
               "Now work through the Theory-of-Mind Analysis steps and return", "Now return"),
              ("ANALYSIS: <steps 1-5>\n\n", ""),
              ("<step 6: your complete step-by-step", "<your complete step-by-step")]
GUIDANCE_EDITS = [("For each reviewer, work through these steps:\n"
                   "1. Theory of Mind: infer HOW the reviewer reached its current answer: the belief or inference process behind it, what it assumes, and how the other reviewers' answers, reasoning, and confidence may have influenced it.\n"
                   "2. Guidance: compare", "For each reviewer, write guidance: compare")]
FORMAT_EDITS = [("THEORY OF MIND: <step 1>\nGUIDANCE: <step 2>", "GUIDANCE: <your guidance>")]


def apply(text, edits, count=1):
    """Apply (old, new) replacements to a prompt text; each must occur."""
    for a, b in edits:
        n = text.count(a)
        assert n == (count if a.startswith("THEORY OF MIND") else 1), (a, n)
        text = text.replace(a, b)
    return text


def compare_with_mmad_tom():
    """Compare the prompts with those of ../mmad_tom."""
    if not REF.exists():
        print("  (skipped: ../mmad_tom not present)")
        return
    P6, T6 = load_prompts(REPO)
    P4, T4 = load_prompts(REF)
    st = {k: {"answer": "X" + k, "reasoning": "because " + k, "confidence": 70} for k in "MPQ"}
    for b in BENCH:
        items = T6[b].load_items(REPO / "data" / DATA[b])[:25]
        p6, p4 = P6.Prompts(T6[b]), P4.Prompts(T4[b])
        assert p6.s0_stop == p4.s0_stop and p6.solve_stop == p4.solve_stop
        assert p6.reviewer_system == p4.reviewer_system and p6.area_chair_system == p4.area_chair_system, b
        for it in items:
            assert p6.s0(it) == p4.s0(it) and p6.area_chair_solve(it) == p4.area_chair_solve(it), (b, it["id"])
            for agent in "MPQ":
                for rnd in (1, 3, 5):
                    v6, v4 = (p.peer_view(agent, st, 0, it["id"], f"S{rnd}") for p in (p6, p4))
                    assert p6.peer_round(it, st[agent], v6, rnd) == (p4.reviewer_system, apply(p4.peer_round(it, st[agent], v4, rnd)[1], PEER_EDITS))
                for rnd in (2, 4):
                    assert p6.area_chair_round(it, st[agent], "Check step 2.", rnd) == p4.area_chair_round(it, st[agent], "Check step 2.", rnd)
            for rnd, prev in ((2, None), (4, {k: "Look at step 1." for k in "MPQ"})):
                for only in (None, "2"):
                    s6, u6 = p6.area_chair_guidance(it, "sol", "agreed_2of2", list("QMP"), st, rnd, prev, only=only)
                    s4, u4 = p4.area_chair_guidance(it, "sol", "agreed_2of2", list("QMP"), st, rnd, prev, only=only)
                    assert s6 == s4 and u6 == apply(apply(u4, GUIDANCE_EDITS), FORMAT_EDITS, 1 if only else 3), (b, it["id"], rnd, only)
        print(f"  ok {b}: prompts = MMAD-ToM except the Theory-of-Mind parts (peer round, guidance)")


def check_reuse_s0(tmp: Path):
    """Check that --reuse-s0 copies Phase 0 exactly and refuses an unsuitable source run."""
    if not REF.exists():
        print("  (skipped: ../mmad_tom not present)")
        return
    for b in ("gsm8k", "cs1qa"):
        source, copy = tmp / "source" / b, tmp / "reuse" / b
        run(b, source, root=REF)
        run(b, copy, "--reuse-s0", str(source), "--log-prompts")
        r_source, r_copy = records(source), records(copy)
        assert len(r_copy) == N and all(r["complete"] and r["s0_reused_from"]["version"] == "mmad_tom" for r in r_copy), b
        for x, y in zip(r_source, r_copy):
            for a in "MPQ":
                s4, s6 = x["stages"]["S0"][a], y["stages"]["S0"][a]
                assert {k: v for k, v in s4.items() if k != "correct" and k != "score_source"} == \
                       {k: v for k, v in s6.items() if k != "correct" and k != "score_source"}, (b, x["qid"], a)
                assert s4["correct"] == s6["correct"], (b, x["qid"], a)
        assert not list((copy / "prompt_log").glob("*__S0__*")), b               # no S0 call was made
        bad = subprocess.run([sys.executable, str(REPO / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N + 3),
                              "--out-dir", str(tmp / "reuse_missing" / b), "--reuse-s0", str(source)], capture_output=True, text=True)
        assert bad.returncode != 0 and "no usable S0 for 3" in bad.stderr, bad.stderr[-300:]
        print(f"  ok {b}: --reuse-s0 copies the source run's Phase 0 exactly (same R0 scores, no S0 call); a missing question is refused")


def staged_equals_single(tmp: Path):
    """Running the stages in groups must give the same records as one run."""
    a, b = tmp / "cs1qa", tmp / "cs1qa_staged"
    for stages, score in (("S0,S1,AC0", False), ("AC0c", False), ("AC2,S2,S3,AC4,S4,S5", False), ("S5", True)):
        run("cs1qa", b, "--stages", stages, *([] if score else ["--no-score"]))
    strip = lambda r: {k: v for k, v in r.items() if k != "errors"}
    assert [strip(x) for x in records(a)] == [strip(x) for x in records(b)]
    print("  ok cs1qa: stage groups of the cluster job (reviewers / judge / reviewers / judge) = one run")


def check_metrics(tmp: Path):
    """Recompute Acc, DR and RR directly from the records and compare them with code/analyze.py."""
    sys.path.insert(0, str(REPO / "code"))
    import analyze
    for b in BENCH:
        recs = records(tmp / b)
        c = {(a, r["index"]): [1 if r["stages"][s][a]["correct"] is True else 0 for s in analyze.STAGES]
             for r in recs for a in "MPQ"}
        analyze.main([str(tmp / b), "--out", str(tmp / b / "analysis")])
        M = json.loads((tmp / b / "analysis" / "metrics.json").read_text(encoding="utf-8"))["metrics"]
        for g, ags in [("M", "M"), ("P", "P"), ("Q", "Q"), ("Mean", "MPQ")]:
            pairs = [k for k in c if k[0] in ags]
            for r in range(6):
                assert math.isclose(sum(c[k][r] for k in pairs) / len(pairs), M[g]["acc"][r]["value"])
                if r == 0:
                    continue
                for name, num, den in [("dr", sum(c[k][r - 1] * (1 - c[k][r]) for k in pairs), sum(c[k][r - 1] for k in pairs)),
                                       ("rr", sum((1 - c[k][r - 1]) * c[k][r] for k in pairs), sum(1 - c[k][r - 1] for k in pairs))]:
                    got = M[g][name][r]["value"]
                    assert (got is None) if den == 0 else math.isclose(num / den, got), (b, g, name, r)
        print(f"  ok {b}: Acc, DR, RR = Eq. 6-8 recomputed literally (all reviewers, Mean, R0-R5)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run_mock(tmp)
        check_rule(tmp)
        compare_with_mmad_tom()
        check_reuse_s0(tmp)
        staged_equals_single(tmp)
        check_metrics(tmp)
    print("all tests passed")
