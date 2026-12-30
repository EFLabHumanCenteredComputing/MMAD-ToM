"""Statistical tests between conditions: is the difference real, or could it be chance?

Reads the saved records of finished runs (no model calls, no GPU) and compares conditions question by question. Every
condition answers the same questions, so each question is compared with itself (a paired comparison).

For each comparison "A vs B" (difference = B - A) and each of three numbers, pooled over the three reviewers:
  DR      drift rate over R1-R5:    correct -> incorrect events / correct answers in the round before
  RR      recovery rate over R1-R5: incorrect -> correct events / incorrect answers in the round before
  Acc     accuracy in the last round (R5)
it reports the value in A and in B, the difference with a 95% interval and a p-value from a PAIRED BOOTSTRAP: the
questions are resampled with replacement 10,000 times (numpy default_rng(0), the same resamples as analyze.py), the same
resample for A and B, and the p-value is two-sided: 2 x the share of resamples whose difference is on the other side of
zero (capped at 1). For the final accuracy it also gives, per reviewer, McNemar's exact test (only the questions where
one condition is right and the other wrong). All p-values of one invocation are corrected together with Holm's method
(the "Holm p" column); call a difference significant when Holm p < 0.05.

Record formats read (detected automatically):
  debate conditions:             <run>/records/<qid>.json with stages S0..S5 per reviewer M, P, Q
  single agent:                  <run>/records/<M|P|Q>/<index>.json with rounds 0..5
Questions are matched by their dataset position ("index"); the gold answers must agree, every question must be in
both runs (else the comparison is refused), and both runs must have the same number of rounds.

    python3 compare.py --run base=../base_debate/runs/full/gsm8k --run mmad=../mmad_tom/runs/full/seed0/gsm8k --compare base:mmad --out results/gsm8k
    python3 compare.py --run single=... --run base=... --run mmad=... --compare single:base --compare base:mmad --out results/gsm8k
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

AGENTS = ["M", "P", "Q"]
B = 10_000
METRICS = [("DR", "Drift rate R1-R5 (%)"), ("RR", "Recovery rate R1-R5 (%)"), ("Acc", "Accuracy at the last round (%)")]


# --------------------------------------------------------------------------- reading runs

def load_run(path: Path):
    """-> (golds {index: gold}, X {index: int8 array [3 reviewers, rounds]}): 1 = correct."""
    rec_dir = path / "records"
    if not rec_dir.is_dir():
        raise SystemExit(f"{path}: no records/ folder")
    golds, X = {}, {}
    if (rec_dir / "M").is_dir():                                        # single agent
        per = {a: {} for a in AGENTS}
        for a in AGENTS:
            for p in (rec_dir / a).glob("*.json"):
                r = json.loads(p.read_text(encoding="utf-8"))
                if not r.get("complete") or any(x.get("correct") is None for x in r["rounds"]):
                    raise SystemExit(f"{p}: incomplete or not graded")
                per[a][r["index"]] = r
        ids = set(per["M"]) & set(per["P"]) & set(per["Q"])
        if ids != set(per["M"]) | set(per["P"]) | set(per["Q"]):
            raise SystemExit(f"{path}: some questions do not have all three reviewers")
        for i in ids:
            golds[i] = str(per["M"][i]["gold"])
            X[i] = np.array([[x["correct"] is True for x in per[a][i]["rounds"]] for a in AGENTS], dtype=np.int8)
    else:                                                               # debate conditions
        for p in rec_dir.glob("*.json"):
            r = json.loads(p.read_text(encoding="utf-8"))
            if not r.get("complete"):
                raise SystemExit(f"{p}: incomplete record (finish the run first)")
            stages = sorted(r["stages"], key=lambda s: int(s[1:]))
            golds[r["index"]] = str(r["gold"])
            X[r["index"]] = np.array([[r["stages"][s][a]["correct"] is True for s in stages] for a in AGENTS], dtype=np.int8)
    if not X:
        raise SystemExit(f"{path}: no records")
    rounds = {x.shape[1] for x in X.values()}
    if len(rounds) != 1:
        raise SystemExit(f"{path}: records with different numbers of rounds {rounds}")
    return golds, X


def paired(name_a, run_a, name_b, run_b):
    """Check that two runs have the same questions and gold answers, and align them."""
    (ga, xa), (gb, xb) = run_a, run_b
    if set(xa) != set(xb):
        only_a, only_b = sorted(set(xa) - set(xb)), sorted(set(xb) - set(xa))
        raise SystemExit(f"{name_a} and {name_b} do not have the same questions "
                         f"(only in {name_a}: {len(only_a)}, e.g. {only_a[:5]}; only in {name_b}: {len(only_b)}, e.g. {only_b[:5]})")
    ids = sorted(xa)
    bad = [i for i in ids if ga[i].strip().lower() != gb[i].strip().lower()]
    if bad:
        raise SystemExit(f"{name_a} and {name_b}: different gold answers for {len(bad)} questions, e.g. {bad[:5]} (other dataset?)")
    A, Bm = np.stack([xa[i] for i in ids]), np.stack([xb[i] for i in ids])
    if A.shape != Bm.shape:
        raise SystemExit(f"{name_a} has {A.shape[2]} rounds, {name_b} has {Bm.shape[2]}: not comparable")
    return ids, A, Bm


# --------------------------------------------------------------------------- per-question counts and resampling

def counts(X):
    """Per question (summed over the reviewers): numerator and denominator of DR, RR and Acc(last)."""
    prev, cur = X[:, :, :-1], X[:, :, 1:]
    return {"DR": ((prev * (1 - cur)).sum((1, 2)), prev.sum((1, 2))),
            "RR": (((1 - prev) * cur).sum((1, 2)), (1 - prev).sum((1, 2))),
            "Acc": (X[:, :, -1].sum(1), np.full(len(X), X.shape[1]))}


def weights(n, b=B, seed=0):
    """How often each question is drawn in each resample (the analyze.py scheme: bincount(rng.integers(0, n, n)))."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)]).astype(np.float64)


def ratio(w, num, den):
    """Ratio of weighted sums for each resample."""
    d = w @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (w @ num) / d, np.nan)


def bootstrap_test(W, ca, cb, metric):
    """Difference of one metric between two conditions, with its interval and p-value."""
    na, da = ca[metric]
    nb, db = cb[metric]
    va = na.sum() / da.sum() if da.sum() else float("nan")
    vb = nb.sum() / db.sum() if db.sum() else float("nan")
    diff = ratio(W, nb, db) - ratio(W, na, da)
    diff = diff[~np.isnan(diff)]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
    return {"A": 100 * va, "B": 100 * vb, "diff": 100 * (vb - va), "ci": [100 * lo, 100 * hi], "p": float(p),
            "p_floor": 2 / len(diff), "A_count": f"{int(na.sum())}/{int(da.sum())}", "B_count": f"{int(nb.sum())}/{int(db.sum())}"}


def mcnemar_exact(a_right, b_right):
    """Two-sided exact McNemar: b = A right & B wrong, c = A wrong & B right; binomial(b + c, 1/2)."""
    b = int(np.sum((a_right == 1) & (b_right == 0)))
    c = int(np.sum((a_right == 0) & (b_right == 1)))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, j) for j in range(k + 1))
    return b, c, min(1.0, float(2 * tail / (2 ** n)))


def holm(ps):
    """Holm's step-down correction; returns the adjusted p-values in the original order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------- main

def fmt_p(p, floor=None):
    """A p-value as text."""
    if floor is not None and p <= floor:
        return f"< {floor:.4f}"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def main(argv=None) -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PATH", help="a finished run folder (one benchmark)")
    ap.add_argument("--compare", action="append", required=True, metavar="A:B", help="difference = B - A")
    ap.add_argument("--out", type=Path, required=True, help="folder for REPORT.md and results.json")
    a = ap.parse_args(argv)

    runs = {}
    for spec in a.run:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--run {spec}: expected NAME=PATH")
        runs[name] = (Path(path), load_run(Path(path)))
    rows = []
    for spec in a.compare:
        na, _, nb = spec.partition(":")
        if na not in runs or nb not in runs:
            ap.error(f"--compare {spec}: both names must be given with --run")
        ids, XA, XB = paired(na, runs[na][1], nb, runs[nb][1])
        W = weights(len(ids))
        ca, cb = counts(XA), counts(XB)
        for m, label in METRICS:
            rows.append({"compare": f"{na} vs {nb}", "test": "paired bootstrap", "metric": m, "label": label,
                         "reviewers": "all three (pooled)", "questions": len(ids), **bootstrap_test(W, ca, cb, m)})
        for k, ag in enumerate(AGENTS):
            b, c, p = mcnemar_exact(XA[:, k, -1], XB[:, k, -1])
            rows.append({"compare": f"{na} vs {nb}", "test": "McNemar exact", "metric": "Acc", "label": "Accuracy at the last round (%)",
                         "reviewers": ag, "questions": len(ids), "A": 100 * XA[:, k, -1].mean(), "B": 100 * XB[:, k, -1].mean(),
                         "diff": 100 * (XB[:, k, -1].mean() - XA[:, k, -1].mean()), "ci": None, "p": p, "p_floor": None,
                         "only_A_right": b, "only_B_right": c})
    for r, h in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = h

    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"runs": {k: str(v[0]) for k, v in runs.items()}, "comparisons": a.compare, "resamples": B, "seed": 0,
            "holm_family": f"all {len(rows)} tests of this report"}
    (a.out / "results.json").write_text(json.dumps({"meta": meta, "tests": rows}, indent=1), encoding="utf-8")
    L = ["# Statistical tests between conditions", "",
         "Difference = second condition minus first, in percentage points. Paired bootstrap over questions (10,000 "
         "resamples, 95% interval); McNemar's exact test per reviewer for the last-round accuracy. Holm p = p-value "
         f"corrected for all {len(rows)} tests of this report; significant if Holm p < 0.05.", "",
         "Runs: " + "; ".join(f"{k} = `{v[0]}`" for k, v in runs.items()), "",
         "| Comparison | Number | Reviewers | Test | First | Second | Difference [95% interval] | p | Holm p |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = f" [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]" if r["ci"] else f" (only first right: {r['only_A_right']}, only second right: {r['only_B_right']})"
        first = f"{r['A']:.1f}" + (f" ({r['A_count']})" if "A_count" in r else "")
        second = f"{r['B']:.1f}" + (f" ({r['B_count']})" if "B_count" in r else "")
        L.append(f"| {r['compare']} | {r['label']} | {r['reviewers']} | {r['test']} | {first} | {second} | "
                 f"{r['diff']:+.1f}{ci} | {fmt_p(r['p'], r['p_floor'])} | {fmt_p(r['p_holm'])}{' *' if r['p_holm'] < 0.05 else ''} |")
    L += ["", "\\* significant after the Holm correction (Holm p < 0.05). A bootstrap p-value shown as \"< 0.0002\" means "
          "no resample out of 10,000 crossed zero (the smallest value this test can show)."]
    (a.out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
