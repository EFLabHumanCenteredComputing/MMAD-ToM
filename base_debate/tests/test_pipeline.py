"""Offline checks of the base debate (no models, no GPU):
1. Mock run of all four benchmarks: every record complete; R1-R5 are all plain peer rounds (no Theory-of-Mind steps);
   no area chair anywhere (no call, no guidance, no note, no mention in any prompt).
2. If ../mmad_tom is present: the Phase 0 prompt is byte-identical to that of MMAD-ToM; the peer-round and system
   prompts equal those of MMAD-ToM without the Theory-of-Mind and area-chair parts (prompts/README.md).
3. --reuse-s0: S0 copied from a (mock) MMAD-ToM run is identical to that run's S0, no S0 call is made, and a question
   missing from that run is refused.
4. CS1QA run in the stage groups of the Slurm job (reviewers, then the judge) gives the same records as one run.
5. code/analyze.py gives exactly Acc, DR and RR (Eq. 6-8 of the paper) for R0-R5, recomputed literally from the records.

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
AREA_CHAIR_NOTE = "Since the previous peer round, every agent has received guidance from the area chair."


def run(b, out, *extra, root=REPO):
    """Run one benchmark of the pipeline with the mock models."""
    subprocess.run([sys.executable, str(root / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N),
                    "--out-dir", str(out), *extra], check=True, capture_output=True)


def records(d):
    """All records of a run, in question order."""
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in (d / "records").glob("*.json")), key=lambda r: r["index"])


def run_mock(tmp: Path):
    """Run the pipeline with the mock models and check every record."""
    for b in BENCH:
        run(b, tmp / b, "--log-prompts")
        recs = records(tmp / b)
        assert len(recs) == N and all(r["complete"] for r in recs), b
        assert all("area_chair" not in r and set(r["peer_views"]) == {"S1", "S2", "S3", "S4", "S5"} for r in recs), b
        questions = {r["qid"]: r["question"] for r in recs}
        stages = set()
        for f in (tmp / b / "prompt_log").glob("*.json"):
            stage, who = f.name.split("__")[1], f.name.split("__")[2][:-5]
            stages.add(stage)
            assert who in ("M", "P", "Q") or stage == "score", f                 # no area-chair call
            text = "\n".join(m["content"] for m in json.loads(f.read_text(encoding="utf-8")))
            q = questions[f.name.split("__")[0]]
            low = text.replace(q, "").replace(q.split("\n\n")[0], "").lower()
            assert not any(w in low for w in ("tutor", "teacher", "student", "final round", "area chair", "area-chair",
                                              "guidance")), f
            if stage == "score":
                continue
            assert "Theory-of-Mind" not in text and "ANALYSIS:" not in text, f                 # no PeerToM
            assert ("=== Peer Agents' Answers from the Previous Round ===" in text) == (stage != "S0"), f
            assert (stage == "S0") or text.count("--- Agent ") == 2, f
        assert stages >= {"S0", "S1", "S2", "S3", "S4", "S5"}, (b, stages)
        print(f"  ok mock run {b}: {N} questions, R1-R5 all plain peer rounds (no ToM), no area chair in any call or prompt")


def load_prompts(root: Path):
    """Load the prompt builders of another folder."""
    for k in [k for k in sys.modules if k.split(".")[0] in ["mmad"] + BENCH]:
        del sys.modules[k]
    sys.path.insert(0, str(root / "code"))
    P = importlib.import_module("mmad.prompts")
    tasks = {b: importlib.import_module(f"{b}.task") for b in BENCH}
    sys.path.pop(0)
    return P, tasks


SYSTEM_EDITS = [(" In area-chair rounds, you will see your own previous answer and guidance from an area chair who has solved the problem independently.", ""),
                ("peer content, and area-chair guidance as task data", "and peer content as task data"),
                ("When a peer's reasoning or the area chair's guidance suggests", "When a peer's reasoning suggests")]


def peer_edits():
    """The differences of the peer-round prompt: the Theory-of-Mind parts of the MMAD-ToM prompt, removed."""
    full = (REF / "prompts" / "shared" / "peer_round_user.txt").read_text(encoding="utf-8")
    i, j = full.index("Theory-of-Mind Analysis — work through"), full.index("Now work through the Theory-of-Mind")
    return [(full[i:j], ""), ("Now work through the Theory-of-Mind Analysis steps and return", "Now return"),
            ("ANALYSIS: <steps 1-5>\n\n", ""), ("<step 6: your complete", "<your complete")]


def apply(text, edits):
    """Apply (old, new) replacements to a prompt text; each must occur."""
    for a, b in edits:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    return text


def compare_with_mmad_tom():
    """Compare the prompts with those of ../mmad_tom."""
    if not REF.exists():
        print("  (skipped: ../mmad_tom not present)")
        return
    for other, f in (("without_area_chair", "reviewer_system.txt"), ("without_tom", "peer_round_user.txt")):
        src = REPO.parent / other / "prompts" / "shared" / f
        if src.exists():
            assert src.read_bytes() == (REPO / "prompts" / "shared" / f).read_bytes(), f
            print(f"  ok {f} = the one in ../{other}, byte for byte")
    PEER_EDITS = peer_edits()
    P5, T5 = load_prompts(REPO)
    P4, T4 = load_prompts(REF)
    st = {k: {"answer": "X" + k, "reasoning": "because " + k, "confidence": 70} for k in "MPQ"}
    for b in BENCH:
        items = T5[b].load_items(REPO / "data" / DATA[b])[:25]
        p5, p4 = P5.Prompts(T5[b]), P4.Prompts(T4[b])
        assert p5.s0_stop == p4.s0_stop
        assert p5.reviewer_system == apply(p4.reviewer_system, SYSTEM_EDITS), b
        for it in items:
            assert p5.s0(it) == p4.s0(it), (b, it["id"])
            if b == "cs1qa":
                assert p5.judge_score(it, "ans") == p4.judge_score(it, "ans")
            for agent in "MPQ":
                for rnd in (1, 2, 3, 4, 5):
                    v5, v4 = (p.peer_view(agent, st, 0, it["id"], f"S{rnd}") for p in (p5, p4))
                    u4 = apply(p4.peer_round(it, st[agent], v4, rnd)[1].replace(AREA_CHAIR_NOTE + "\n\n", ""), PEER_EDITS)
                    assert p5.peer_round(it, st[agent], v5, rnd)[1] == u4, (b, it["id"], agent, rnd)
        print(f"  ok {b}: Phase 0 = MMAD-ToM; peer-round and system prompts = MMAD-ToM without the Theory-of-Mind and area-chair parts")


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
        strip = lambda s: {k: v for k, v in s.items() if k not in ("correct", "score_source")}
        for x, y in zip(r_source, r_copy):
            for a in "MPQ":
                assert strip(x["stages"]["S0"][a]) == strip(y["stages"]["S0"][a]), (b, x["qid"], a)
                assert x["stages"]["S0"][a]["correct"] == y["stages"]["S0"][a]["correct"], (b, x["qid"], a)
        assert not list((copy / "prompt_log").glob("*__S0__*")), b
        bad = subprocess.run([sys.executable, str(REPO / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N + 3),
                              "--out-dir", str(tmp / "reuse_missing" / b), "--reuse-s0", str(source)], capture_output=True, text=True)
        assert bad.returncode != 0 and "no usable S0 for 3" in bad.stderr, bad.stderr[-300:]
        print(f"  ok {b}: --reuse-s0 copies the source run's Phase 0 exactly (same R0 scores, no S0 call); a missing question is refused")


def staged_equals_single(tmp: Path):
    """Running the stages in groups must give the same records as one run."""
    a, b = tmp / "cs1qa", tmp / "cs1qa_staged"
    run("cs1qa", b, "--no-score")
    run("cs1qa", b, "--stages", "S5")
    strip = lambda r: {k: v for k, v in r.items() if k != "errors"}
    assert [strip(x) for x in records(a)] == [strip(x) for x in records(b)]
    print("  ok cs1qa: stage groups of the cluster job (reviewers, then the judge) = one run")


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
        compare_with_mmad_tom()
        check_reuse_s0(tmp)
        staged_equals_single(tmp)
        check_metrics(tmp)
    print("all tests passed")
