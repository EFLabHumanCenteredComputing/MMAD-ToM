"""Team answer by majority vote: the same rule for every method. Reads finished runs; never changes them.

Rule, for the three reviewers' answers after a round:
  1. At least two answers are the same  -> that answer is the team answer.
  2. All three are different            -> one of them is picked at random, with a fixed seed. Random tie-breaking as in
     Becker et al. (2025, arXiv 2502.19559, App. A) and Agrawal et al. (2025, arXiv 2510.02377).
"The same": GSM8K the same number; CommonsenseQA and MMLU-Pro the same letter; CS1QA the same meaning, decided by
Qwen3.5-9B with the answer-match prompt of MMAD-ToM (prompts/answer_match_user.txt). The vote never sees the
correct answer. A missing answer is the same as nothing and is picked only if all three are missing (then: incorrect).
CS1QA: the answer that matches the most others is the team answer (if several match equally, one of them at random); its
grade was already given in the run.
Voted rounds: R0 and R5 (iMAD: first and final answer).

  python vote.py pairs                  writes cs1qa_pairs.jsonl (the CS1QA answer pairs that need the model)
  sbatch match_cs1qa.sbatch          cs1qa_pairs.jsonl -> cs1qa_labels.jsonl
  python vote.py table                  results/votes.md and results/votes.json; CS1QA only where all labels are there
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUBSET = ROOT / "base_debate" / "config" / "mmlupro_sf373_indices.txt"          # the 373 MMLU-Pro questions
BENCH = {"gsm8k": 1319, "commonsenseqa": 1221, "cs1qa": 1847, "mmlupro": 373}
# method -> {seed: folder with one sub-folder per dataset}; a run that is not there is skipped and listed
RUNS = {
    "Single agent": {k: ROOT / "single_agent" / "runs" / "full" / (f"seed{k}" if k else "") for k in range(3)},
    "Base debate": {k: ROOT / "base_debate" / "runs" / "full" / (f"seed{k}" if k else "") for k in range(3)},
    "MMAD-ToM": {k: ROOT / "mmad_tom" / "runs" / "full" / f"seed{k}" for k in range(3)},
    "MMAD-ToM without area chair": {0: ROOT / "without_area_chair" / "runs" / "full"},
    "MMAD-ToM without Theory of Mind": {0: ROOT / "without_tom" / "runs" / "full"},
    "iMAD": {k: ROOT / "imad" / "runs" / "full" / f"seed{k}" for k in range(3)},
    "Stay-Focused": {k: ROOT / "stay_focused" / "outputs" / "debate" / "policy" / f"{{bench}}/seed{k}" for k in range(3)},
    "MMAD-ToM, larger models": {k: ROOT / "mmad_tom_large" / "runs" / "full" / f"seed{k}" for k in range(3)},
}
ROUNDS = ("first", "final")


# ------------------------------------------------------------------ reading: {index: {round: [(answer, correct) x 3]}}
def folder(base, bench):
    """The run folder of one benchmark."""
    return Path(str(base).format(bench=bench)) if "{bench}" in str(base) else base / bench


def read_run(path):
    """None if the run is missing or incomplete."""
    out = {}
    if (path / "per_question.csv").exists():                                       # iMAD
        if not (path / "CHECK.md").read_text(encoding="utf-8").startswith("# CHECK_PASSED"):
            return None
        with open(path / "per_question.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                q = out.setdefault(int(r["index"]), {k: {} for k in ROUNDS})
                for k in ROUNDS:
                    q[k][r["agent"]] = (r[f"{k}_answer"] or None, r[f"{k}_correct"] == "1")
        return {i: {k: [q[k][a] for a in "MPQ"] for k in ROUNDS} for i, q in out.items()}
    rec = path / "records"
    if not rec.is_dir():
        return None
    if (rec / "M").is_dir():                                                       # single agent
        for a in "MPQ":
            for p in (rec / a).glob("*.json"):
                r = json.loads(p.read_text(encoding="utf-8"))
                if not r.get("complete"):
                    return None
                q = out.setdefault(r["index"], {k: [] for k in ROUNDS})
                for k, t in (("first", 0), ("final", 5)):
                    q[k].append((r["rounds"][t]["extracted_answer"], r["rounds"][t]["correct"]))
        return out
    for p in rec.glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if "stages" in r:                                                          # debate conditions
            if not r.get("complete"):
                return None
            out[r["index"]] = {k: [(r["stages"][s][a]["answer"], r["stages"][s][a]["correct"]) for a in "MPQ"]
                               for k, s in (("first", "S0"), ("final", "S5"))}
        else:                                                                      # Stay-Focused
            if r["status"] != "ok":
                return None
            out[r["index"]] = {k: [(m["answer"], m["correct"]) for m in r["rounds"][t]] for k, t in (("first", 0), ("final", 5))}
    return out


def load(bench):
    """-> {method: {seed: run}}, [missing]"""
    runs, missing = {}, []
    ids = {int(x) for x in re.findall(r"\d+", SUBSET.read_text(encoding="utf-8"))} if bench == "mmlupro" else None
    for m, seeds in RUNS.items():
        for s, base in seeds.items():
            r = read_run(folder(base, bench))
            if r is not None and ids and ids < set(r):          # keep only the 373-question subset
                r = {i: q for i, q in r.items() if i in ids}
            if r is None or len(r) != BENCH[bench] or any(len(q[k]) != 3 for q in r.values() for k in ROUNDS):
                missing.append(f"{m}, seed {s}")
                continue
            for q in r.values():
                for k in ROUNDS:
                    assert all(isinstance(c, bool) or a is None for a, c in q[k]), (m, s, "answer without a grade")
            runs.setdefault(m, {})[s] = r
    sets = {frozenset(r) for x in runs.values() for r in x.values()}
    assert len(sets) == 1, f"{bench}: the runs do not have the same questions"
    return runs, missing


# ------------------------------------------------------------------ the vote
def number(x):
    """The answer as a number; None if it is not one."""
    try:
        return float(str(x).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def pair_id(index, a, b):
    """The pair is compared once, whatever the order and whichever runs it appears in."""
    a, b = sorted((a.strip(), b.strip()))
    return hashlib.sha256(json.dumps([index, a, b], ensure_ascii=False).encode()).hexdigest()[:24]


def same(bench, index, a, b, labels):
    """True if two answers are the same: number, option letter, or meaning label (CS1QA)."""
    if a is None or b is None or not str(a).strip() or not str(b).strip():
        return False
    if bench == "gsm8k":
        x, y = number(a), number(b)
        return a.strip() == b.strip() if x is None or y is None else math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
    if bench == "cs1qa":
        return a.strip() == b.strip() or labels[pair_id(index, a, b)] is True        # KeyError: label missing
    return a.strip().upper() == b.strip().upper()


def vote(bench, index, seed, rnd, states, labels=None):
    """-> dict(correct, kind, expected): kind = 3 same / 2 same / all different; expected = chance that a random pick
    among the candidates is correct (shows that the fixed seed does not decide the result)."""
    ans = [a for a, _ in states]
    m = [[i == j or same(bench, index, ans[i], ans[j], labels) for j in range(3)] for i in range(3)]
    n = [sum(row) for row in m]
    cand = [i for i in range(3) if n[i] == max(n) and ans[i] is not None and str(ans[i]).strip()]
    kind = "all different" if max(n) == 1 else "3 same" if sum(n) == 9 else "2 same"
    if not cand:
        return {"pick": None, "correct": False, "kind": kind, "expected": 0.0}
    r = random.Random(int(hashlib.sha256(f"{seed}|{bench}|{index}|{rnd}".encode()).hexdigest()[:16], 16))
    pick = r.choice(cand)
    ok = [bool(states[i][1]) for i in cand]
    return {"pick": pick, "correct": bool(states[pick][1]), "kind": kind, "expected": sum(ok) / len(ok)}


# ------------------------------------------------------------------ commands
def cmd_pairs(out):
    """Write the pairs of different CS1QA answers that need a meaning label."""
    runs, missing = load("cs1qa")
    seen = {}
    for seeds in runs.values():
        for r in seeds.values():
            for i, q in r.items():
                for k in ROUNDS:
                    a = [x for x, _ in q[k]]
                    for x, y in ((0, 1), (0, 2), (1, 2)):
                        if a[x] and a[y] and a[x].strip() and a[y].strip() and a[x].strip() != a[y].strip():
                            lo, hi = sorted((a[x].strip(), a[y].strip()))
                            seen.setdefault(pair_id(i, lo, hi), {"index": i, "a": lo, "b": hi})
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for pid, p in sorted(seen.items(), key=lambda t: (t[1]["index"], t[0])):
            f.write(json.dumps({"id": pid, **p}, ensure_ascii=False) + "\n")
    print(f"{len(seen)} different CS1QA pairs -> {out}")
    print("not included (missing or incomplete):", "; ".join(missing) or "none")


def read_labels(path):
    """The meaning labels by pair id."""
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["id"]: r["same"] for r in rows}


def ci(per_question, B=10_000):
    """95% interval: questions resampled; per_question = mean over the seeds, one value per question."""
    x, rng = np.asarray(per_question, float), np.random.default_rng(0)
    means = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(B // 500)])
    return [100 * float(v) for v in np.percentile(means, [2.5, 97.5])]


def cmd_table(labels_path, out):
    """Write the table of majority-vote accuracy."""
    labels, res, notes = read_labels(labels_path), {}, []
    for bench in BENCH:
        runs, missing = load(bench)
        notes += [f"{bench}: {m} is missing or incomplete" for m in missing]
        for m, seeds in runs.items():
            got = {}
            for s, r in seeds.items():
                idx = sorted(r)
                try:
                    got[s] = {k: [vote(bench, i, s, k, r[i][k], labels) for i in idx] for k in ROUNDS}
                except KeyError:
                    notes.append(f"{bench}: {m}, seed {s} has no CS1QA meaning labels")
            if not got:
                continue
            entry = {"seeds": sorted(got)}
            for k in ROUNDS:
                v = [got[s][k] for s in sorted(got)]
                acc = [100 * np.mean([x["correct"] for x in t]) for t in v]
                one = [100 * np.mean([bool(c) for i in sorted(seeds[s]) for _, c in seeds[s][i][k]]) for s in sorted(got)]
                entry[k] = {
                    "vote": float(np.mean(acc)), "vote_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
                    "vote_ci": ci(np.mean([[x["correct"] for x in t] for t in v], 0)),
                    "vote_expected": float(np.mean([100 * np.mean([x["expected"] for x in t]) for t in v])),
                    "all_different": float(np.mean([100 * np.mean([x["kind"] == "all different" for x in t]) for t in v])),
                    "reviewer_mean": float(np.mean(one)), "per_seed": [float(a) for a in acc]}
            if bench == "cs1qa":
                ids = {pair_id(i, a[x], a[y]) for s in got for i in seeds[s] for k in ROUNDS
                       for a in [[z for z, _ in seeds[s][i][k]]] for x, y in ((0, 1), (0, 2), (1, 2))
                       if a[x] and a[y] and a[x].strip() and a[y].strip() and a[x].strip() != a[y].strip()}
                entry["unreadable_labels"] = sum(labels[i] is None for i in ids)
            res.setdefault(bench, {})[m] = entry
    out.mkdir(exist_ok=True)
    (out / "votes.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Team accuracy by majority vote", "",
         "All values in %. Mean ± SD over the seeds; [95% interval, questions resampled 10,000 times]. "
         "If all three answers differ, one is picked at random with a fixed seed.", ""]
    for bench, ms in res.items():
        L += [f"## {bench} ({BENCH[bench]} questions)", "",
              "| Method | Seeds | Vote, R0 | Vote, R5 | One reviewer, R5 (mean) | All three differ, R0 | All three differ, R5 | Vote R5, average over every possible random pick |",
              "|---|---|---|---|---|---|---|---|"]
        for m, e in ms.items():
            def show(x):
                """One table cell: accuracy, standard deviation and interval."""
                return f"{x['vote']:.1f}" + (f" ± {x['vote_sd']:.1f}" if x["vote_sd"] is not None else "") + f" [{x['vote_ci'][0]:.1f}, {x['vote_ci'][1]:.1f}]"
            L.append(f"| {m} | {len(e['seeds'])} | {show(e['first'])} | {show(e['final'])} | {e['final']['reviewer_mean']:.1f} | "
                     f"{e['first']['all_different']:.1f} | {e['final']['all_different']:.1f} | {e['final']['vote_expected']:.1f} |")
        L.append("")
    L += ["iMAD: R0 = first answer, R5 = final answer. The single agent and iMAD have no debate between the three models; the vote is added here.", ""]
    L += ["## Not included", ""] + ([f"- {n}" for n in notes] or ["- nothing"])
    (out / "votes.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pairs", "table"])
    ap.add_argument("--pairs", type=Path, default=HERE / "cs1qa_pairs.jsonl")
    ap.add_argument("--labels", type=Path, default=HERE / "cs1qa_labels.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    cmd_pairs(a.pairs) if a.command == "pairs" else cmd_table(a.labels, a.out)
