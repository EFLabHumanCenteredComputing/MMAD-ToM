"""Offline checks of MMAD-ToM with larger models (no models, no GPU):
1. Mock run of all four benchmarks: every record complete; round plan R1/R3/R5 peer rounds (PeerToM), R2/R4 area-chair
   rounds (own state + guidance, no peers); the after-area-chair note only in R3 and R5; consistent role names in every
   prompt; the R4 guidance prompt shows the R2 guidance, the R2 prompt does not.
2. Area-chair rule in every record: solve 1 = solve 2 -> agreed_2of2 (solve 1, no solve 3); otherwise solve 3, and
   agreed_2of3 with the agreeing earlier solve (solve 1 first), else fallback = solve 3 (the latest).
3. If ../mmad_tom is present: every prompt file is byte-identical to the one in ../mmad_tom (only the models differ).
4. --reuse-s0: S0 copied from a finished run is identical to that run's S0 (no S0 call); a source run with other
   reviewer models is refused.
5. The steps of the Slurm job (reviewers together for S0+S1, S2+S3, S4+S5; the area-chair steps AC0+AC0c+AC2 and AC4;
   then scoring alone) give exactly the records of one run; a stage whose previous stage is missing returns exit code 1.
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
LARGE_MODELS = {"M": "mistralai/Mistral-Small-24B-Instruct-2501", "P": "microsoft/phi-4", "Q": "Qwen/Qwen2.5-32B-Instruct",
             "area_chair": "meta-llama/Llama-3.3-70B-Instruct", "judge": "Qwen/Qwen3.5-9B"}
BENCH = ["gsm8k", "commonsenseqa", "cs1qa", "mmlupro"]
DATA = {"gsm8k": "gsm8k_test.json", "commonsenseqa": "commonsenseqa_validation.json",
        "cs1qa": "cs1qa_test_cleaned.jsonl", "mmlupro": "mmlupro_test.json"}
N = 20
NOTE = "Since the previous peer round, every agent has received guidance from the area chair."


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
        assert all(set(r["peer_views"]) == {"S1", "S3", "S5"} for r in recs), b
        assert all(r["models"] == LARGE_MODELS for r in recs), b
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


def compare_with_mmad_tom():
    """Compare the prompts with those of ../mmad_tom."""
    if not REF.exists():
        print("  (skipped: ../mmad_tom not present)")
        return
    rel = lambda root: sorted(p.relative_to(root / "prompts") for p in (root / "prompts").rglob("*.*") if p.name != "README.md")
    assert rel(REPO) == rel(REF)
    for f in rel(REPO):
        assert (REPO / "prompts" / f).read_bytes() == (REF / "prompts" / f).read_bytes(), f
    print(f"  ok all {len(rel(REPO))} prompt files = those of ../mmad_tom, byte for byte")


def check_reuse_s0(tmp: Path):
    """Check that --reuse-s0 copies Phase 0 exactly and refuses an unsuitable source run."""
    source, copy = tmp / "gsm8k", tmp / "reuse" / "gsm8k"          # source: the mock run of check 1
    run("gsm8k", copy, "--reuse-s0", str(source), "--log-prompts")
    strip = lambda s: {k: v for k, v in s.items() if k not in ("correct", "score_source")}
    for x, y in zip(records(source), records(copy)):
        assert y["complete"] and y["s0_reused_from"]["version"] == "mmad_tom_large"
        for a in "MPQ":
            assert strip(x["stages"]["S0"][a]) == strip(y["stages"]["S0"][a]), (x["qid"], a)
    assert not list((copy / "prompt_log").glob("*__S0__*"))
    print("  ok gsm8k: --reuse-s0 copies the source run's Phase 0 exactly (no S0 call)")
    if REF.exists():
        source = tmp / "source" / "gsm8k"
        run("gsm8k", source, root=REF)
        bad = subprocess.run([sys.executable, str(REPO / "code" / "gsm8k" / "run.py"), "--backend", "mock", "--limit", str(N),
                              "--out-dir", str(tmp / "reuse_refused"), "--reuse-s0", str(source)], capture_output=True, text=True)
        assert bad.returncode != 0 and "other reviewer models" in bad.stderr, bad.stderr[-300:]
        print("  ok --reuse-s0 from a run with other reviewer models is refused")


def one_at_a_time_equals_single(tmp: Path):
    """The order of scripts/slurm/common.sh."""
    plan = ["S0,S1", "AC0,AC0c,AC2", "S2,S3", "AC4", "S4,S5"]         # step ... reviewers / step ... "$ac"
    for b in ("gsm8k", "cs1qa"):
        a, s = tmp / b, tmp / f"{b}_one_at_a_time"
        blocked = subprocess.run([sys.executable, str(REPO / "code" / b / "run.py"), "--backend", "mock", "--limit", str(N),
                                  "--out-dir", str(s), "--stages", "AC2", "--no-score"], capture_output=True, text=True)
        assert blocked.returncode == 1 and "[incomplete]" in blocked.stdout, blocked.stdout[-300:]
        for stages in plan:
            run(b, s, "--stages", stages, "--no-score")
        run(b, s, "--stages", "none")
        strip = lambda r: {k: v for k, v in r.items() if k != "errors"}
        assert [strip(x) for x in records(a)] == [strip(x) for x in records(s)], b
        print(f"  ok {b}: the cluster job's steps (reviewers together, area chair alone) = one run; a blocked stage exits 1")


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


def check_gpu_layout():
    """scripts/slurm: 4 A100s per job, every model bf16 (no quantization), the reviewers on separate GPUs at once,
    the 70B area chair over all 4 GPUs; on a shared GPU the memory shares add up to at most 0.95."""
    root = Path(__file__).resolve().parents[1] / "scripts" / "slurm"
    sh = (root / "common.sh").read_text(encoding="utf-8")
    for f in ("pilot.sbatch", "run.sbatch"):
        sb = (root / f).read_text(encoding="utf-8")
        assert "#SBATCH --gres=gpu:a100:4" in sb and "h200" not in sb.lower(), f
    assert "--quantization" not in sh and "fp8" not in sh.lower() and "--dtype bfloat16 --tensor-parallel-size" in sh
    assert 'serve "$G0" mistralai/Mistral-Small-24B-Instruct-2501' in sh and 'serve "$G1" microsoft/phi-4' in sh
    assert 'serve "$G2,$G3" Qwen/Qwen2.5-32B-Instruct' in sh
    if "AC_ID=" in sh:
        assert sh.count('serve "$GPUS" "$AREA_CHAIR_DIR"') == 2
        ac = float(sh.split('AC_UTIL_WITH_JUDGE="${AC_UTIL_WITH_JUDGE:-')[1].split("}")[0])
        jd = float(sh.split('JUDGE_UTIL_WITH_AC="${JUDGE_UTIL_WITH_AC:-')[1].split("}")[0])
        assert ac + jd <= 0.95, (ac, jd)
    print("  ok GPU layout: 4 A100s, bf16, no quantization; reviewers on GPU 1 / 2 / 3+4"
          + ("; area chair over the 4 GPUs" if "AC_ID=" in sh else ""))


def check_s0_tags():
    """The S0 reader also accepts the final answer as a tag or heading, and a plain "Final answer:" line still wins."""
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    for b, v, w in (("gsm8k", "27", "5"), ("commonsenseqa", "E", "B"), ("mmlupro", "E", "B")):
        read = importlib.import_module(f"{b}.answer_extraction").extract_s0
        for t in (f"<Final answer>\n{v}\n\nConfidence: 95", f"<Final answer: {v}>\n\n<Confidence: 95>",
                  f"<Final answer:>\n{v}\n\n<Confidence:>\n95", f"<Final answer>: {v}\n\nConfidence: 95",
                  f"### Final Answer:\n{v}\n\n### Confidence:\n95", f"Final answer: {v}\n\nConfidence: 95"):
            r = read("Reasoning: x\n\n<Initial answer>\n" + w + "\n\n" + t)
            assert (r["answer"], r["confidence"]) == (v, 95), (b, t, r)
        assert read(f"<Final answer>\n{w}\nFinal answer: {v}")["answer"] == v
        assert read(f"<Initial answer>\n{v}\n\n<Self-Reflection>\nok")["answer"] is None
    print("  ok S0 reader: tag and heading forms of the final answer")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        check_gpu_layout()
        check_s0_tags()
        run_mock(tmp)
        check_rule(tmp)
        compare_with_mmad_tom()
        check_reuse_s0(tmp)
        one_at_a_time_equals_single(tmp)
        check_metrics(tmp)
    print("all tests passed")
