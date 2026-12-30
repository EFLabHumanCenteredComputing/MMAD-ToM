"""Offline checks of compare.py with made-up runs (no models, no GPU):
1. The values of each condition = a literal recount from the records (DR, RR over R1-R5; accuracy at R5).
2. McNemar's exact test and Holm's correction = hand-computed values.
3. The same condition against itself: difference 0, p = 1; a clearly different condition: p < 0.05.
4. The single-agent and the debate record layout of the same answers give the same results.
5. Runs with different questions, different gold answers or different numbers of rounds are refused.

    python3 test_compare.py
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

AGENTS = ["M", "P", "Q"]


def write_debate(d: Path, X, golds):
    """Write a small run in the record layout of the debate conditions."""
    (d / "records").mkdir(parents=True)
    for i, (x, g) in enumerate(zip(X, golds)):
        rec = {"qid": f"q-{i}", "index": i, "gold": g, "complete": True,
               "stages": {f"S{r}": {a: {"correct": bool(x[k, r])} for k, a in enumerate(AGENTS)} for r in range(x.shape[1])}}
        (d / "records" / f"q-{i}.json").write_text(json.dumps(rec))


def write_single(d: Path, X, golds):
    """Write a small run in the record layout of the single agent."""
    for k, a in enumerate(AGENTS):
        (d / "records" / a).mkdir(parents=True)
        for i, (x, g) in enumerate(zip(X, golds)):
            rec = {"index": i, "agent": a, "gold": g, "complete": True,
                   "rounds": [{"round": r, "correct": bool(x[k, r])} for r in range(x.shape[1])]}
            (d / "records" / a / f"{i:06d}.json").write_text(json.dumps(rec))


def run(*args):
    """Run compare.py and return its output."""
    return subprocess.run([sys.executable, str(HERE / "compare.py"), *args], capture_output=True, text=True)


def main():
    """Read the options and run the steps described at the top of this file."""
    rng = np.random.default_rng(1)
    n, R = 300, 6
    golds = [str(i % 7) for i in range(n)]
    XA = (rng.random((n, 3, R)) < 0.6).astype(np.int8)
    XB = np.maximum.accumulate(XA, axis=2)                          # B never drifts: correct stays correct
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        write_debate(t / "A", XA, golds)
        write_debate(t / "B", XB, golds)
        write_single(t / "A_single", XA, golds)

        # 1. literal recount
        out = t / "out"
        r = run("--run", f"A={t / 'A'}", "--run", f"B={t / 'B'}", "--run", f"A1={t / 'A_single'}",
                "--compare", "A:B", "--compare", "A1:A", "--out", str(out))
        assert r.returncode == 0, r.stderr
        res = json.loads((out / "results.json").read_text())["tests"]
        get = lambda c, m, rev="all three (pooled)": next(x for x in res if x["compare"] == c and x["metric"] == m and x["reviewers"] == rev)
        for X, side in ((XA, "A"), (XB, "B")):
            dr_num = sum(X[q, k, s - 1] == 1 and X[q, k, s] == 0 for q in range(n) for k in range(3) for s in range(1, R))
            dr_den = sum(X[q, k, s - 1] == 1 for q in range(n) for k in range(3) for s in range(1, R))
            rr_num = sum(X[q, k, s - 1] == 0 and X[q, k, s] == 1 for q in range(n) for k in range(3) for s in range(1, R))
            rr_den = sum(X[q, k, s - 1] == 0 for q in range(n) for k in range(3) for s in range(1, R))
            acc = X[:, :, -1].sum() / (3 * n)
            assert math.isclose(get("A vs B", "DR")[side], 100 * dr_num / dr_den), side
            assert math.isclose(get("A vs B", "RR")[side], 100 * rr_num / rr_den), side
            assert math.isclose(get("A vs B", "Acc")[side], 100 * acc), side
        print("  ok values of each condition = literal recount (DR, RR over R1-R5; accuracy at R5)")

        # 2. McNemar and Holm by hand
        a = np.array([1] * 10 + [0] * 2 + [1] * 5)
        b = np.array([0] * 10 + [1] * 2 + [1] * 5)
        assert compare.mcnemar_exact(a, b) == (10, 2, 2 * (1 + 12 + 66) / 4096)
        assert compare.holm([0.01, 0.04, 0.03, 0.2]) == [0.04, 0.09, 0.09, 0.2]
        print("  ok McNemar exact (b=10, c=2 -> p=0.0386) and Holm = hand-computed values")

        # 3. identical -> p = 1; clearly different -> p < 0.05
        same = get("A1 vs A", "DR")
        assert same["diff"] == 0 and same["p"] == 1.0
        assert get("A vs B", "DR")["B"] == 0 and get("A vs B", "DR")["p"] < 0.05 and get("A vs B", "DR")["p_holm"] < 0.05
        print("  ok same answers: difference 0, p = 1; a condition that never drifts: p < 0.05")

        # 4. single-agent layout = debate layout (A1 vs A gave difference 0 above for every test)
        assert all(x["diff"] == 0 for x in res if x["compare"] == "A1 vs A")
        print("  ok the single-agent and the debate record layout read the same answers")

        # 5. refusals
        write_debate(t / "fewer", XA[:-5], golds[:-5])
        write_debate(t / "othergold", XA, ["x"] + golds[1:])
        write_debate(t / "fewer_rounds", XA[:, :, :5], golds)
        for other, msg in (("fewer", "do not have the same questions"), ("othergold", "different gold answers"),
                           ("fewer_rounds", "rounds")):
            r = run("--run", f"A={t / 'A'}", "--run", f"X={t / other}", "--compare", "A:X", "--out", str(t / "o2"))
            assert r.returncode != 0 and msg in r.stderr, (other, r.stderr[-200:])
        print("  ok refused: different questions, different gold answers, different numbers of rounds")
    print("all tests passed")


if __name__ == "__main__":
    main()
