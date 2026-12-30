"""iMAD baseline, all steps. One process = one language model (--agent) on one dataset (--bench); saved work is skipped.

    python code/run.py critique --bench gsm8k --agent M --seed 0 --out runs/full/seed0/gsm8k --url http://127.0.0.1:PORT/v1
    python code/run.py gate     --bench gsm8k --agent M --seed 0 --out runs/full/seed0/gsm8k
    python code/run.py debate   --bench gsm8k --agent M --seed 0 --out runs/full/seed0/gsm8k --url ...
    python code/run.py grade    --bench cs1qa --seed 0 --out runs/full/seed0/cs1qa --url ...     (Qwen3.5-9B, all 3 models)
    python code/run.py train    --agent M                  (after: critique --bench pubmedqa --seed 0 --out classifier)

Files: <out>/<agent>/critique/<index>.json, gate.json, debate/<index>.json, grades.json
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import debate as dbt  # noqa: E402
import sa_common as sa  # noqa: E402
import selfcritique  # noqa: E402

CLASSIFIER = Path(os.environ.get("IMAD_CLASSIFIER", c.REPO / "classifier"))


def choose(items, ids, limit=None):
    """--ids: comma-separated indices, or 'sf373' for the 373-question MMLU-Pro subset."""
    if ids == "sf373":
        ids = (c.REPO / "config" / "mmlupro_sf373_indices.txt").read_text()
    idx = [int(x) for x in ids.split(",") if x.strip()] if ids else list(range(len(items)))
    if limit and limit < len(idx):                                    # evenly spaced over the dataset
        idx = [idx[k * (len(idx) - 1) // (limit - 1)] for k in range(limit)] if limit > 1 else idx[:1]
    return idx


def parallel(name, todo, work, threads):
    """Run the work for every open question in parallel; returns the number of failures."""
    t0, errors = time.time(), 0
    print(f"[{name}] {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(work, t): t for t in todo}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001  (nothing is saved for this question; the next run repeats it)
                errors += 1
                print(f"  [error] {futures[f]}: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr, flush=True)
            if n % 100 == 0 or n == len(todo):
                print(f"  [{name}] {n}/{len(todo)} errors={errors} ({time.time() - t0:.0f}s)", flush=True)
    return errors


def records(folder, idx=None):
    """Load the saved records; stops if one is missing."""
    paths = sorted(folder.glob("*.json")) if idx is None else [folder / f"{i:06d}.json" for i in idx]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{folder}: {len(missing)} questions missing, e.g. {missing[:3]}; run the step before this one again")
    return [c.load_json(p) for p in paths]


def config(a, idx, data_path):
    """Settings of this output folder; a later step with other settings is refused."""
    cfg = {"method": "iMAD", "bench": a.bench, "run_seed": a.seed, "questions": idx, "debate_all": a.all,
           "models": c.MODELS, "temperature": c.TEMPERATURE, "top_p": c.TOP_P, "max_tokens": c.MAX_TOKENS,
           "max_rounds": c.MAX_ROUNDS, "attempts": [selfcritique.ATTEMPTS, dbt.DEBATER_ATTEMPTS, dbt.JUDGE_ATTEMPTS],
           "data_file": data_path.name, "data_sha256": c.sha(data_path.read_bytes()),
           "prompts_sha256": {p.stem: c.sha(p.read_text(encoding="utf-8")) for p in sorted((c.REPO / "prompts").glob("*.txt"))},
           "code_sha256": {p.name: c.sha(p.read_text(encoding="utf-8")) for p in
                           [c.REPO / "code" / f for f in ("common.py", "selfcritique.py", "debate.py", "gate.py",
                                                          "feature_extractor.py", "sa_common.py")]}}
    path = a.out / "run_config.json"
    if not path.exists():
        c.save_json(path, cfg)
        return
    old = c.load_json(path)
    diff = [k for k in cfg if old.get(k) != cfg[k]]
    if diff:
        raise SystemExit(f"{path}: {diff} differ from the saved run; use a new output folder (or remove the old one)")


def critique(a, items, idx):
    """Step 1: self-critique of every question."""
    folder, client = a.out / a.agent / "critique", c.Client(a.url)

    def one(i):
        c.save_json(folder / f"{i:06d}.json", selfcritique.run(client, items[i], a.agent, a.seed))
    todo = [i for i in idx if not (folder / f"{i:06d}.json").exists()]
    return parallel(f"critique {a.bench} {a.agent}", todo, one, a.threads)


def gate(a, items, idx):
    """Step 2: the trained classifier decides which questions are debated."""
    import gate as g
    folder = CLASSIFIER / a.agent
    if not (folder / "training.json").exists():
        raise SystemExit(f"no trained classifier in {folder}; run the training job first")
    recs = records(a.out / a.agent / "critique", idx)
    out = g.decide(recs, {i: items[i].question for i in idx}, folder)
    out["classifier_sha256"] = c.sha((folder / "classifier.pt").read_bytes())
    path = a.out / a.agent / "gate.json"
    if path.exists() and c.load_json(path)["classifier_sha256"] != out["classifier_sha256"]:
        raise SystemExit(f"{path} was made with another classifier; use a new output folder")
    c.save_json(path, out)
    n = sum(q["debate"] for q in out["questions"].values())
    print(f"[gate {a.bench} {a.agent}] debate {n}/{len(idx)} questions (threshold {out['threshold']})", flush=True)
    return 0


def debates(a, items, idx):
    """Step 3: debate the selected questions."""
    folder, client = a.out / a.agent / "debate", c.Client(a.url)
    decision = c.load_json(a.out / a.agent / "gate.json")["questions"]
    crit = {r["index"]: r for r in records(a.out / a.agent / "critique", idx)}
    chosen = [i for i in idx if crit[i]["answer"] is not None and (a.all or decision[str(i)]["debate"])]

    def one(i):
        c.save_json(folder / f"{i:06d}.json", dbt.Debate(client, items[i], crit[i], a.seed).run())
    todo = [i for i in chosen if not (folder / f"{i:06d}.json").exists()]
    return parallel(f"debate {a.bench} {a.agent}", todo, one, a.threads)


def grade(a, items, idx):
    """Grade CS1QA with the Qwen3.5-9B judge (temperature 0). The same answer is graded once."""
    template = (c.REPO / "prompts" / "judge_cs1qa.txt").read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    client, errors = c.Client(a.url), 0
    for agent in c.MODELS:
        base = a.out / agent
        wanted = {(r["index"], r["answer"]) for r in records(base / "critique", idx)}
        if (base / "debate").exists():
            wanted |= {(r["index"], v) for r in records(base / "debate") for v in r["answer_by_round"].values()}
        path = base / "grades.json"
        done = c.load_json(path) if path.exists() else {}
        todo = sorted((i, v) for i, v in wanted if v is not None and v not in done.get(str(i), {}))

        def one(t):
            i, answer = t
            row = items[i].row
            prompt = sa.fill(template, {"question": "\0Q", "code": "\0C", "reference_answer": "\0R", "candidate_answer": "\0A"})
            for key, value in (("\0Q", row["question"]), ("\0C", row.get("code") or ""), ("\0R", row["answer"]), ("\0A", answer)):
                prompt = prompt.replace(key, value)
            r = client.complete(c.GRADER, prompt, None, 32, 0, 1.0, {"chat_template_kwargs": {"enable_thinking": False}})
            try:
                verdict = sa.extract_verdict(r["text"]) if r["finish_reason"] != "length" else None
            except ValueError:
                verdict = None                                       # no label: counted incorrect
            done.setdefault(str(i), {})[answer] = {"correct": verdict is True, "no_label": verdict is None, "text": r["text"]}
        errors += parallel(f"grade {agent}", todo, one, a.threads)
        c.save_json(path, done)
    return errors


def train(a):
    """Train the classifier of one model on its PubMedQA self-critiques."""
    import gate as g
    items, data_path = c.load_items("pubmedqa")
    folder = CLASSIFIER / a.agent
    recs = records(folder / "critique", range(len(items)))
    info = g.train(recs, {i.index: i.question for i in items}, folder, a.agent)
    show = ("replies_used", "train", "held_out", "correct_in_train", "threshold", "held_out_macro_f1_at_threshold",
            "held_out_roc_auc", "held_out_debate_rate")
    print(f"[train {a.agent}] " + ", ".join(f"{k}={info[k]:.3f}" if isinstance(info[k], float) else f"{k}={info[k]}" for k in show))
    return 0


def main(argv=None):
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["critique", "gate", "debate", "grade", "train"])
    ap.add_argument("--bench", choices=sorted(c.BENCH))
    ap.add_argument("--agent", choices=sorted(c.MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--url")
    ap.add_argument("--ids")
    ap.add_argument("--limit", type=int, help="pilot: this many questions, evenly spaced")
    ap.add_argument("--all", action="store_true", help="pilot only: debate every question, to test the debate code")
    ap.add_argument("--threads", type=int, default=64)
    a = ap.parse_args(argv)
    if a.step == "train":
        return train(a)
    items, data_path = c.load_items(a.bench)
    idx = choose(items, a.ids, a.limit)
    config(a, idx, data_path)
    errors = {"critique": critique, "gate": gate, "debate": debates, "grade": grade}[a.step](a, items, idx)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
