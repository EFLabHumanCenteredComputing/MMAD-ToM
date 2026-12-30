"""Offline checks of MMAD-ToM (no models, no GPU):
1. Mock run of all four benchmarks: every record complete; round plan R1/R3/R5 peer rounds (PeerToM), R2/R4 area-chair
   rounds (own state + guidance, no peers); the after-area-chair note only in R3 and R5; consistent role names in every
   prompt; the R4 guidance prompt shows the R2 guidance, the R2 prompt does not.
2. Area-chair rule in every record: solve 1 = solve 2 -> agreed_2of2 (solve 1, no solve 3); otherwise solve 3, and
   agreed_2of3 with the agreeing earlier solve (solve 1 first), else fallback = solve 3 (the latest).
3. CS1QA run in the stage groups of the Slurm job (reviewers / judge in turn) gives the same records as one run.
4. code/analyze.py gives exactly Acc, DR and RR (Eq. 6-8 of the paper) for R0-R5, recomputed literally from the records.

    python3 tests/test_pipeline.py
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = ["gsm8k", "commonsenseqa", "cs1qa", "mmlupro"]
N = 20
NOTE = "Since the previous peer round, every agent has received guidance from the area chair."


def run(b, out, *extra):
    """Run one benchmark of the pipeline with the mock models."""
    subprocess.run([sys.executable, str(REPO / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N),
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
        assert all(set(r["peer_views"]) == {"S1", "S3", "S5"} for r in recs), b
        questions = {r["qid"]: r["question"] for r in recs}
        for f in (tmp / b / "prompt_log").glob("*.json"):
            stage = f.name.split("__")[1]
            text = "\n".join(m["content"] for m in json.loads(f.read_text(encoding="utf-8")))
            q = questions[f.name.split("__")[0]]
            low = text.replace(q, "").replace(q.split("\n\n")[0], "").lower()     # the wording check skips the question
            assert not any(w in low for w in ("tutor", "teacher", "student", "final round")), f
            if stage == "score" or stage == "AC0c":
                continue
            assert ("Theory-of-Mind Analysis" in text) == (stage in ("S1", "S3", "S5")), f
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
                assert all(e["guidance"][k] for k in "MPQ"), (r["qid"], g)       # every reviewer: area-chair guidance
                single += len(e["single_reviewer_calls"])
                for k in "MPQ":                                                 # and that text is what it received
                    sent = json.loads((tmp / b / "prompt_log" / f"{r['qid']}__{st}__{k}.json").read_text(encoding="utf-8"))
                    assert e["guidance"][k].strip() in sent[-1]["content"], (r["qid"], st, k)
        assert single > 0, b                                                    # the one-reviewer path ran
        print(f"  ok mock run {b}: {N} questions, P/AC/P/AC/P round plan, notes only in R3/R5, "
              f"every reviewer got area-chair guidance ({single} one-reviewer calls)")


def check_rule(tmp: Path):
    """Check the area chair's adopted solution in every record."""
    for b in BENCH:
        if b == "cs1qa":
            continue                                    # compared by the judge (mock: normalized text), see check 4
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
            assert ac["answer"] == a[ac["adopted_solve"] - 1] and ac["solution"] == ac["solves"][ac["adopted_solve"] - 1]["raw"]
        print(f"  ok {b}: area-chair solution = agreed 2/2, else 2 of 3, else the latest solve")


def staged_equals_single(tmp: Path):
    """The CS1QA job runs the stages in groups (common.sh); the records must equal those of one run."""
    a, b = tmp / "cs1qa", tmp / "cs1qa_staged"
    for stages, score in (("S0,S1,AC0", False), ("AC0c", False), ("AC2,S2,S3,AC4,S4,S5", False), ("S5", True)):
        run("cs1qa", b, "--stages", stages, *([] if score else ["--no-score"]))
    ra, rb = records(a), records(b)
    strip = lambda r: {k: v for k, v in r.items() if k != "errors"}
    assert [strip(x) for x in ra] == [strip(x) for x in rb]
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
        staged_equals_single(tmp)
        check_metrics(tmp)
    print("all tests passed")
