"""MMAD-ToM with larger models, shared by every benchmark. Entry points: code/<benchmark>/run.py.

The method is the one in ../mmad_tom (prompts, decoding, seeds, peer order, area-chair procedure, answer extraction and
scoring); only the models are larger: Mistral-Small-24B-Instruct-2501, phi-4 and Qwen2.5-32B-Instruct as reviewers and
Llama-3.3-70B-Instruct as the area chair, all in bf16. scripts/slurm/common.sh loads the three reviewers together, or
the area chair over four GPUs. Phase 0 and five rounds:

    S0    reviewers   R0, Phase 0: independent solve (the benchmark's single-agent prompt)
    S1    reviewers   R1, peer round with Theory of Mind (PeerToM), the peers' S0
    AC0   area chair  two independent solves from the question alone (temperature 0, then 0.7)
    AC0c  area chair  compare solve 1 and 2 (code; CS1QA: the judge). If they differ: solve 3 (temperature 0.7) and
                      compare it with solve 1 and 2. Adopted solution: the agreed answer (agreed_2of2 / agreed_2of3,
                      solve 1 preferred), else the latest solve (fallback). The gold answer is never used.
    AC2   area chair  R2 guidance: ONE call per question; the adopted solution, its status and all three reviewers' S1;
                      ChairToM for each reviewer, then one guidance text per reviewer (never the final answer)
    S2    reviewers   R2, area-chair round: own S1 and its guidance (no peers)
    S3    reviewers   R3, peer round with Theory of Mind (PeerToM), the peers' S2, with the after-area-chair note
    AC4   area chair  R4 guidance: as AC2 on the reviewers' S3, plus its own R2 guidance to each reviewer
    S4    reviewers   R4, area-chair round: own S3 and its guidance
    S5    reviewers   R5, peer round with Theory of Mind (PeerToM), the peers' S4, with the after-area-chair note
    then scoring      every reviewer state (exact match, or the judge for CS1QA) and the area chair's solves

Stages run synchronously: a stage finishes for every question (and every reviewer) before the next one starts, and a
unit reads only states saved by earlier stages. One JSON record per question is the checkpoint: running the same
command again runs only what is missing. The gold answer is used only in scoring.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

from mmad import VERSION
from mmad import leak as LK
from mmad import parsing as PA
from mmad.client import ChatClient, request_seed
from mmad.prompts import PROMPTS_DIR, Prompts, to_messages

REPO = Path(__file__).resolve().parents[2]
CODE = REPO / "code"
AGENTS = ["M", "P", "Q"]   # the three reviewers
MODELS = {"M": "mistralai/Mistral-Small-24B-Instruct-2501", "P": "microsoft/phi-4", "Q": "Qwen/Qwen2.5-32B-Instruct",
          "area_chair": "meta-llama/Llama-3.3-70B-Instruct", "judge": "Qwen/Qwen3.5-9B"}
# Every model in bf16, no quantization. The 70B area chair (~141 GB of weights) is split over 4 A100-80GB (vLLM tensor
# parallel 4, scripts/slurm/common.sh). Recorded in run_config.json.
AREA_CHAIR_PRECISION = "bf16 (no quantization), vLLM tensor parallel over 4 A100-80GB"
ROLES = AGENTS + ["area_chair", "judge"]
# Decoding: reviewers; area-chair solves (solve 1 greedy, solves 2 and 3 sampled); area-chair guidance (one call for
# all three reviewers).
REVIEWER_GEN = {"temperature": 0.3, "top_p": 0.9, "max_tokens": 2048}
AC_SOLVE_GEN = [{"temperature": 0.0, "top_p": 1.0, "max_tokens": 2048},     # solve 1
                {"temperature": 0.7, "top_p": 0.9, "max_tokens": 2048},     # solve 2
                {"temperature": 0.7, "top_p": 0.9, "max_tokens": 2048}]     # solve 3, only if solve 1 and 2 disagree
AC_GUIDANCE_GEN = {"temperature": 0.3, "top_p": 0.9, "max_tokens": 1200}
GUIDANCE_RESAMPLES = 3      # guidance call re-sampled up to 3 times while a reviewer's guidance is missing
_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}            # Qwen3.5 judge
JUDGE_LABEL_GEN = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32, "extra_body": _NO_THINKING}
STAGES = ["S0", "S1", "S2", "S3", "S4", "S5"]
PEER_STAGES = ("S1", "S3", "S5")
SAME, DIFFERENT, UNDETERMINED = "same", "different", "undetermined"
_SAVE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- records

def record_path(out_dir: Path, qid: str) -> Path:
    """The file that holds the record of one question."""
    return out_dir / "records" / f"{qid}.json"


def load_or_init(ctx, item: Dict) -> Dict:
    """Load the saved record of a question, or start an empty one."""
    p = record_path(ctx.args.out_dir, item["id"])
    if p.exists():
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("version") != VERSION or rec.get("seed") != ctx.args.seed or rec.get("task") != ctx.task.NAME:
            raise SystemExit(f"{p} was produced by another version, seed or task; use a new --out-dir")
        return rec
    return {"qid": item["id"], "index": item["index"], "task": ctx.task.NAME, "source_id": item.get("source_id"),
            "question": item["question"], "gold": item["gold"], "version": VERSION, "seed": ctx.args.seed,
            "models": dict(MODELS), "stages": {s: {} for s in STAGES}, "peer_views": {s: {} for s in PEER_STAGES},
            "area_chair": {"order": None, "AC0": {}, "AC2": {}, "AC4": {}}, "errors": [], "complete": False}


def save(out_dir: Path, rec: Dict) -> None:
    """Save one record."""
    # atomic write (temporary file + rename): an interrupted job never leaves a half-written record
    p = record_path(out_dir, rec["qid"])
    p.parent.mkdir(parents=True, exist_ok=True)
    with _SAVE_LOCK:
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)


def set_path(rec: Dict, path: tuple, value) -> None:
    """Set a value inside a nested dictionary, creating the levels on the way."""
    d = rec
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


# --------------------------------------------------------------------------- model calls

def log_prompt(ctx, rec, stage: str, who: str, messages: List[Dict]) -> None:
    """--log-prompts: keep the exact messages of every call (for checking a run by hand)."""
    if ctx.args.log_prompts:
        d = ctx.args.out_dir / "prompt_log"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{rec['qid']}__{stage}__{who}.json").write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")


def call(ctx, rec, role: str, stage: str, who: str, system: str, user: str, gen: Dict, attempt=0) -> Dict:
    """One model call with the sampling seed of this question, stage, role and attempt."""
    msgs = to_messages(MODELS[role], system, user)
    log_prompt(ctx, rec, stage, who, msgs)
    return ctx.clients[role].complete(msgs, gen["max_tokens"], gen["temperature"], gen["top_p"],
                                      request_seed(rec["seed"], rec["qid"], stage, who, attempt), gen.get("extra_body"),
                                      gen.get("stop"))


def check_answer(ctx, item, state: Dict) -> Dict:
    """A task may require more of an answer than its extractor checks (MMLU-Pro: a letter of an option the question
    has). An answer that fails is recorded as no answer, with the reason; it is never replaced by a guess."""
    valid = getattr(ctx.task, "valid_answer", None)
    if valid and state["answer"] is not None and not valid(item, state["answer"]):
        state["extraction"] = dict(state["extraction"], rejected_answer=state["answer"], failure_reason="not_an_option")
        state["answer"], state["parse_status"] = None, "failed"
    return state


def reviewer_call(ctx, rec, item, stage: str, agent: str, system: str, user: str, parse: Callable,
                  stop: Optional[List[str]] = None) -> Dict:
    """One reviewer output. The answer is extracted at run time from the slot the model declared;
    that answer is the one shown in later prompts and the one scored. S1-S5: an output without an answer is re-sampled once
    (--format-retries); S0 never is (as in the single-agent baseline). `stop`: S0 only (section_stops)."""
    retries = 0 if stage == "S0" else ctx.args.format_retries
    gen = dict(REVIEWER_GEN, stop=stop) if stop else REVIEWER_GEN
    failed = []
    for attempt in range(1 + retries):
        out = call(ctx, rec, agent, stage, agent, system, user, gen, attempt)
        state = check_answer(ctx, item, parse(ctx.X, out["text"], out.get("finish_reason")))
        state.update(finish_reason=out.get("finish_reason"), stop_reason=out.get("stop_reason"), usage=out.get("usage"))
        if state["answer"] is not None or attempt == retries:
            state.update(format_retries=attempt, failed_attempts=failed)
            return state
        failed.append({"raw": out["text"], "finish_reason": out.get("finish_reason"), "extraction": state["extraction"]})


# --------------------------------------------------------------------------- stage units
# A unit only READS the record and returns [(path, value), ...]; the main thread applies the updates and saves,
# so concurrent units never modify a record while it is being written.

def _have(rec, stage):
    """True if all three reviewers have finished this stage."""
    return all(a in rec["stages"][stage] for a in AGENTS)


def unit_s0(ctx, rec, agent, item):
    """S0: one reviewer solves the question alone."""
    s, u = ctx.P.s0(item)
    return [(("stages", "S0", agent), reviewer_call(ctx, rec, item, "S0", agent, s, u, PA.parse_single_agent, ctx.P.s0_stop))]


def _unit_peer(stage: str, prev: str, round_num: int):
    """The unit of a peer round: one reviewer reads its own and the peers' previous states."""
    def unit(ctx, rec, agent, item):
        view = ctx.P.peer_view(agent, rec["stages"][prev], rec["seed"], rec["qid"], stage)
        s, u = ctx.P.peer_round(item, rec["stages"][prev][agent], view, round_num)
        return [(("peer_views", stage, agent), [[label, key] for label, key, _ in view]),
                (("stages", stage, agent), reviewer_call(ctx, rec, item, stage, agent, s, u, PA.parse_round))]
    return unit


def compare(ctx, rec, item, who: str, a: Optional[str], b: Optional[str]):
    """Are two area-chair answers the same? GSM8K / CommonsenseQA / MMLU-Pro: code.
    CS1QA: one judge call (the answer-match prompt). A missing answer is never the same."""
    if a is None or b is None:
        return DIFFERENT, {"method": "missing_answer"}
    kind = ctx.task.COMPARE
    if kind == "letter":
        return (SAME if a.strip().upper() == b.strip().upper() else DIFFERENT), {"method": "code"}
    if kind == "number":
        try:
            same = math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
        except ValueError:
            same = False
        return (SAME if same else DIFFERENT), {"method": "code"}
    s, u = ctx.P.answer_match(item, a, b)
    out = call(ctx, rec, "judge", "AC0c", who, s, u, JUDGE_LABEL_GEN)
    label = PA.parse_equivalence(out["text"], out.get("finish_reason"))
    res = SAME if label is True else (DIFFERENT if label is False else UNDETERMINED)
    return res, {"method": "judge", "label": label, "raw": out["text"], "finish_reason": out.get("finish_reason")}


def solve(ctx, rec, item, k: int) -> Dict:
    """Area-chair solve k (1-3) from the question alone."""
    s, u = ctx.P.area_chair_solve(item)
    gen = dict(AC_SOLVE_GEN[k - 1], stop=ctx.P.solve_stop)
    out = call(ctx, rec, "area_chair", "AC0", f"solve{k}", s, u, gen)
    st = check_answer(ctx, item, PA.parse_single_agent(ctx.X, out["text"], out.get("finish_reason")))
    st.update(finish_reason=out.get("finish_reason"), stop_reason=out.get("stop_reason"), usage=out.get("usage"),
              gen=dict(AC_SOLVE_GEN[k - 1]))
    return st


def unit_ac_solve(ctx, rec, _, item):
    """AC0: solves 1 and 2."""
    return [(("area_chair", "AC0", "solves"), [solve(ctx, rec, item, 1), solve(ctx, rec, item, 2)])]


def unit_ac_settle(ctx, rec, _, item):
    """AC0c: the adopted solution. Solve 1 and 2 the same -> agreed_2of2 (solve 1). Otherwise solve 3, compared with
    solve 1, then with solve 2 -> agreed_2of3 (the agreeing earlier solve; solve 1 first). No agreement -> fallback:
    the latest solve (solve 3)."""
    solves = [dict(s) for s in rec["area_chair"]["AC0"]["solves"]]

    def ans(k):
        """The extracted answer of solve k."""
        return solves[k - 1]["answer"]

    comps = {"1v2": compare(ctx, rec, item, "1v2", ans(1), ans(2))}
    if comps["1v2"][0] == SAME:
        status, adopted = "agreed_2of2", 1
    else:
        if len(solves) < 3:
            solves.append(solve(ctx, rec, item, 3))
        comps["3v1"] = compare(ctx, rec, item, "3v1", ans(3), ans(1))
        if comps["3v1"][0] == SAME:
            status, adopted = "agreed_2of3", 1
        else:
            comps["3v2"] = compare(ctx, rec, item, "3v2", ans(3), ans(2))
            status, adopted = ("agreed_2of3", 2) if comps["3v2"][0] == SAME else ("fallback", 3)
    ac0 = {"solves": solves, "compare": {k: {"result": v[0], **v[1]} for k, v in comps.items()},
           "status": status, "adopted_solve": adopted, "answer": ans(adopted), "solution": solves[adopted - 1]["raw"]}
    return [(("area_chair", "AC0"), ac0)]


def _unit_guidance(stage: str, seen: str, round_num: int, previous: Optional[str] = None):
    """AC2 / AC4: one area-chair call per question with all three reviewers' states of the previous round. Every
    reviewer must receive guidance written by the area chair; there is no fixed replacement text:
      1. the call is re-sampled (up to GUIDANCE_RESAMPLES times, new seed each time) while a reviewer's GUIDANCE is
         missing or cut off;
      2. a reviewer whose guidance is still missing gets one call for that reviewer only (same prompt, the area chair
         still sees all three reviewers; the output asks for that reviewer's block only), re-sampled as in step 1;
      3. if that also fails, the unit fails: the error is recorded, the question does not go on, and the next
         invocation tries again with new seeds.
    Only GUIDANCE reaches the reviewer; the THEORY OF MIND part stays in the record."""
    def unit(ctx, rec, _, item):
        ac = rec["area_chair"]
        order = ac["order"] or ctx.P.reviewer_order(rec["seed"], rec["qid"])
        prev = ac[previous]["guidance"] if previous else None
        # a re-invocation after a failed unit draws new samples (seeds depend on the attempt number)
        base = 100 * sum(1 for e in rec["errors"] if e.get("stage") == stage)
        calls, got = [], {}

        def sample(who, s, u, want):
            """Call the area chair until every wanted reviewer has guidance, up to the re-sample limit."""
            for attempt in range(1 + GUIDANCE_RESAMPLES):
                out = call(ctx, rec, "area_chair", stage, who, s, u, AC_GUIDANCE_GEN, base + attempt)
                parsed = PA.parse_guidance(out["text"], out.get("finish_reason"))
                calls.append({"who": who, "attempt": base + attempt, "raw": out["text"],
                              "finish_reason": out.get("finish_reason"), "usage": out.get("usage")})
                for lab in want:
                    blk = parsed.get(lab) or {}
                    if blk.get("guidance") and lab not in got:
                        got[lab] = dict(blk, source=f"{who}, call {attempt + 1}")
                if all(lab in got for lab in want):
                    return

        s, u = ctx.P.area_chair_guidance(item, ac["AC0"]["solution"], ac["AC0"]["status"], order, rec["stages"][seen],
                                         round_num, prev)
        labels = [str(i + 1) for i in range(len(order))]
        sample("all", s, u, labels)
        for lab in [x for x in labels if x not in got]:
            s1, u1 = ctx.P.area_chair_guidance(item, ac["AC0"]["solution"], ac["AC0"]["status"], order,
                                               rec["stages"][seen], round_num, prev, only=lab)
            sample(f"reviewer{lab}", s1, u1, [lab])
        if not all(lab in got for lab in labels):
            raise RuntimeError(f"{stage}: no guidance for reviewer(s) {[x for x in labels if x not in got]} "
                               f"after {len(calls)} area-chair calls")
        guidance = {k: got[str(i + 1)]["guidance"] for i, k in enumerate(order)}
        choices = LK.item_choices(ctx.task.NAME, item)
        entry = {"guidance": guidance, "tom": {k: got[str(i + 1)].get("tom") for i, k in enumerate(order)},
                 "source": {k: got[str(i + 1)]["source"] for i, k in enumerate(order)},
                 "contains_area_chair_answer": {k: LK.leaked(ctx.task.NAME, guidance[k], ac["AC0"]["answer"], choices)
                                                for k in order},
                 "resampled": len([c for c in calls if c["who"] == "all"]) > 1,
                 "single_reviewer_calls": sorted({c["who"] for c in calls if c["who"] != "all"}),
                 "calls": calls}
        return [(("area_chair", "order"), order), (("area_chair", stage), entry)]
    return unit


def _unit_ac_round(stage: str, prev: str, ac_stage: str, round_num: int):
    """The unit of an area-chair round: one reviewer reads its own previous state and its guidance."""
    def unit(ctx, rec, agent, item):
        g = rec["area_chair"][ac_stage]["guidance"][agent]      # always written by the area chair (see _unit_guidance)
        s, u = ctx.P.area_chair_round(item, rec["stages"][prev][agent], g, round_num)
        return [(("stages", stage, agent), reviewer_call(ctx, rec, item, stage, agent, s, u, PA.parse_round))]
    return unit


def _ac(rec, *path) -> bool:
    """True if this part of the area chair's record exists."""
    d = rec["area_chair"]
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return False
        d = d[k]
    return True


# (name, unit, per-question stage?, ready(rec), done(rec, agent)); ready() is the stage barrier.
PIPELINE = [
    ("S0", unit_s0, False, lambda r: True, lambda r, a: a in r["stages"]["S0"]),
    ("S1", _unit_peer("S1", "S0", 1), False, lambda r: _have(r, "S0"), lambda r, a: a in r["stages"]["S1"]),
    ("AC0", unit_ac_solve, True, lambda r: True, lambda r, a: _ac(r, "AC0", "solves")),
    ("AC0c", unit_ac_settle, True, lambda r: _ac(r, "AC0", "solves"), lambda r, a: _ac(r, "AC0", "status")),
    ("AC2", _unit_guidance("AC2", "S1", 2), True, lambda r: _have(r, "S1") and _ac(r, "AC0", "status"),
     lambda r, a: _ac(r, "AC2", "guidance")),
    ("S2", _unit_ac_round("S2", "S1", "AC2", 2), False, lambda r: _ac(r, "AC2", "guidance"),
     lambda r, a: a in r["stages"]["S2"]),
    ("S3", _unit_peer("S3", "S2", 3), False, lambda r: _have(r, "S2"), lambda r, a: a in r["stages"]["S3"]),
    ("AC4", _unit_guidance("AC4", "S3", 4, previous="AC2"), True, lambda r: _have(r, "S3"),
     lambda r, a: _ac(r, "AC4", "guidance")),
    ("S4", _unit_ac_round("S4", "S3", "AC4", 4), False, lambda r: _ac(r, "AC4", "guidance"),
     lambda r, a: a in r["stages"]["S4"]),
    ("S5", _unit_peer("S5", "S4", 5), False, lambda r: _have(r, "S4"), lambda r, a: a in r["stages"]["S5"]),
]
STAGE_NAMES = [p[0] for p in PIPELINE]


def generation_done(rec) -> bool:
    """True if every stage of this question is finished."""
    return all(done(rec, a) for _, _, per_q, _, done in PIPELINE for a in ([None] if per_q else AGENTS))


def run_stage(ctx, name, unit, per_question, ready, done, records, items) -> Dict[str, int]:
    """Run one stage for every ready question (and reviewer), concurrently, saving each record as soon as one of
    its units finishes. A failing unit is logged in rec["errors"] and stays missing, so the next invocation retries
    it; its question is blocked from later stages until it succeeds."""
    who = [None] if per_question else [a for a in AGENTS if a in ctx.args.agents]
    jobs = [(rec, a, item) for rec, item in zip(records, items) if ready(rec) for a in who if not done(rec, a)]
    stats = {"run": 0, "error": 0, "blocked": sum(1 for rec in records if not ready(rec))}
    if not jobs:
        return stats
    with ThreadPoolExecutor(max_workers=ctx.args.concurrency) as pool:
        futs = {pool.submit(unit, ctx, rec, a, item): (rec, a) for rec, a, item in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            rec, a = futs[fut]
            try:
                for path, value in fut.result():
                    set_path(rec, path, value)
                stats["run"] += 1
            except Exception as e:   # keep going; the unit is retried on the next invocation
                stats["error"] += 1
                rec["errors"].append({"stage": name, "agent": a, "error": str(e)[:500], "time": time.time()})
            save(ctx.args.out_dir, rec)
            if i % 100 == 0 or i == len(futs):
                print(f"  [{name}] {i}/{len(futs)} done, errors={stats['error']}", flush=True)
    return stats


# --------------------------------------------------------------------------- scoring (the gold answer is used only here)

def _correct(ctx, rec, item, state: Dict, key: tuple) -> None:
    """Score one state in place: GSM8K / CommonsenseQA: run-time answer == gold; CS1QA: the judge's verdict."""
    if state.get("answer") is None:
        state["correct"], state["score_source"] = False, "no_answer"
    elif ctx.task.SCORING == "exact":
        state["correct"], state["score_source"] = state["answer"] == rec["gold"], "exact"
    else:
        if "judge" not in state:
            s, u = ctx.P.judge_score(item, state["answer"])
            out = call(ctx, rec, "judge", "score", "_".join(map(str, key)), s, u, JUDGE_LABEL_GEN)
            state["judge"] = {"raw": out["text"], "finish_reason": out.get("finish_reason"),
                              "verdict": PA.parse_verdict(out["text"], out.get("finish_reason"))}
        v = state["judge"]["verdict"]
        state["correct"], state["score_source"] = v is True, ("judge" if v is not None else "judge_no_label")


def score_record(ctx, rec, item) -> None:
    """Every reviewer state of R0-R5, and (statistics only) the area chair's solves and adopted answer."""
    for stage in STAGES:
        for agent, st in rec["stages"][stage].items():
            _correct(ctx, rec, item, st, (stage, agent))
    ac0 = rec["area_chair"]["AC0"]
    for k, sv in enumerate(ac0["solves"], 1):
        _correct(ctx, rec, item, sv, ("AC0", f"solve{k}"))
    ac0["correct"] = ac0["solves"][ac0["adopted_solve"] - 1]["correct"]


def score_all(ctx, records, items) -> int:
    """Score every finished record; returns the number of complete records."""
    if ctx.task.SCORING == "judge" and "judge" not in ctx.clients:
        print("[score] skipped: this benchmark is scored by the judge, and no judge endpoint was given")
        return 0
    by_id = {it["id"]: it for it in items}

    def work(rec):
        """Score one record and save it."""
        try:
            if generation_done(rec):
                score_record(ctx, rec, by_id[rec["qid"]])
                rec["complete"] = True
        except Exception as e:   # this record stays incomplete; it is retried on the next invocation
            rec["complete"] = False
            rec["errors"].append({"stage": "score", "agent": None, "error": str(e)[:500], "time": time.time()})
        save(ctx.args.out_dir, rec)

    with ThreadPoolExecutor(max_workers=ctx.args.concurrency) as pool:
        list(pool.map(work, records))
    return sum(1 for r in records if r.get("complete"))


# --------------------------------------------------------------------------- main

def sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


S0_SCORE_FIELDS = ("correct", "score_source")


def reread_s0(ctx, item, agent: str, state: Dict) -> Dict:
    """Read the saved S0 reply with this run's reader: an answer or confidence that the source run could not read is
    filled in. An answer that was read before must stay the same, otherwise the run stops."""
    new = check_answer(ctx, item, PA.parse_single_agent(ctx.X, state["raw"], state.get("finish_reason")))
    if state["answer"] is not None and new["answer"] != state["answer"]:
        raise SystemExit(f"--reuse-s0 {item['id']} {agent}: the saved answer {state['answer']!r} would change to {new['answer']!r}")
    if (new["answer"], new["confidence"]) == (state["answer"], state["confidence"]):
        return state
    return {**state, **new}


def reuse_s0(ctx, records: List[Dict], items: List[Dict], src: Path) -> int:
    """--reuse-s0 <run folder of the same target with the same reviewers>: copy the three reviewers' Phase 0 (S0)
    states instead of generating them (by default S0 is generated). Refused unless the source run used the
    same data file (sha256), seed, task and reviewer models, and each source record has the same index, question and
    gold answer and all three S0 states. Every selected question must be found (no silent mix of copied and new S0).
    The saved replies are read again (reread_s0). The scoring fields are dropped and recomputed in this run; a CS1QA judge verdict is kept (the same judge call on
    the same answer). Returns the number of records filled now (records that already have S0 are left as they are)."""
    cfg_path = src / "run_config.json"
    if not cfg_path.exists():
        raise SystemExit(f"--reuse-s0 {src}: no run_config.json (not a run folder)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    want = {"data_sha256": sha256(ctx.args.data), "seed": ctx.args.seed, "task": ctx.task.NAME}
    bad = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
    if bad:
        raise SystemExit(f"--reuse-s0 {src}: the source run differs in {bad}")
    src_models = {a: (cfg.get("models") or {}).get(a) for a in AGENTS}
    if src_models != {a: MODELS[a] for a in AGENTS}:
        raise SystemExit(f"--reuse-s0 {src}: that run used other reviewer models {src_models}")
    item_of = {it["id"]: it for it in items}
    todo = [r for r in records if not _have(r, "S0")]
    found, missing = [], []
    for rec in todo:
        p = record_path(src, rec["qid"])
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        if (old is None or (old.get("index"), old.get("question"), old.get("gold")) != (rec["index"], rec["question"], rec["gold"])
                or not all(a in old["stages"].get("S0", {}) for a in AGENTS)):
            missing.append(rec["qid"])
        else:
            found.append((rec, old))
    if missing:
        raise SystemExit(f"--reuse-s0 {src}: no usable S0 for {len(missing)} of {len(todo)} question(s), e.g. {missing[:5]}")
    for rec, old in found:
        for a in AGENTS:
            rec["stages"]["S0"][a] = reread_s0(ctx, item_of[rec["qid"]], a, {k: v for k, v in old["stages"]["S0"][a].items()
                                                                             if k not in S0_SCORE_FIELDS})
        rec["s0_reused_from"] = {"run_dir": str(src), "version": old.get("version")}
        save(ctx.args.out_dir, rec)
    return len(found)


def make_clients(args, task, items) -> Dict[str, object]:
    """One client per model role, from the endpoints file (or the mock)."""
    if args.backend == "mock":
        from mmad import mock
        return {role: mock.MockClient(role, task, items) for role in ROLES}
    cfg = json.loads(Path(args.endpoints).read_text())
    key = os.getenv(args.api_key_env)
    return {role: ChatClient(cfg[role]["base_url"], cfg[role].get("model", MODELS[role]), key, args.timeout, args.retries)
            for role in ROLES if role in cfg}


def main(task, argv=None) -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=f"MMAD-ToM with larger models ({VERSION}) on {task.LABEL}. " + __doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("MMAD_DATA_DIR", REPO / "data")) / task.DATA_FILE)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--endpoints", type=Path, help="JSON {role: {base_url[, model]}} for M, P, Q, area_chair, judge")
    ap.add_argument("--backend", choices=["api", "mock"], default="api")
    ap.add_argument("--api-key-env", default="MODEL_API_KEY")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ids", type=lambda x: [int(v) for v in x.split(",")], help="dataset indices, e.g. 0,1,2")
    ap.add_argument("--expect-n", type=int, help="refuse to run unless the dataset has exactly this many items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--format-retries", type=int, default=1, help="S1-S5: re-sample an output without an answer")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--stages", type=lambda x: [] if x == "none" else x.split(","), default=STAGE_NAMES,
                    help="subset of " + ",".join(STAGE_NAMES) + ", or none (only scoring)")
    ap.add_argument("--agents", type=lambda x: x.split(","), default=AGENTS,
                    help="reviewer stages only for these reviewers, e.g. M (one model loaded at a time)")
    ap.add_argument("--reuse-s0", type=Path, metavar="RUN_DIR",
                    help="copy the reviewers' Phase 0 (S0) from this run folder (same target, same reviewers)")
    ap.add_argument("--no-score", action="store_true", help="do not score after generation")
    ap.add_argument("--log-prompts", action="store_true")
    args = ap.parse_args(argv)
    if args.backend == "api" and not args.endpoints:
        ap.error("--endpoints is required with --backend api")
    unknown = [s for s in args.stages if s not in STAGE_NAMES] + [a for a in args.agents if a not in AGENTS]
    if unknown:
        ap.error(f"unknown stages or reviewers {unknown}")

    all_items = task.load_items(args.data)
    if args.expect_n is not None and len(all_items) != args.expect_n:
        raise SystemExit(f"{args.data}: {len(all_items)} items, expected {args.expect_n}")
    if len({it["id"] for it in all_items}) != len(all_items):
        raise SystemExit(f"{args.data}: duplicate question ids")
    idx = args.ids if args.ids else list(range(len(all_items)))[args.offset: args.offset + args.limit if args.limit else None]
    items = [all_items[i] for i in idx]
    ctx = SimpleNamespace(args=args, task=task, X=task.X, P=Prompts(task), clients=None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = [load_or_init(ctx, it) for it in items]
    ctx.clients = make_clients(args, task, items)

    files = sorted(list((CODE / "mmad").glob("*.py")) + list((CODE / task.FOLDER).glob("*.py")))
    prompt_files = sorted(p for p in PROMPTS_DIR.rglob("*") if p.suffix in (".txt", ".json"))
    cfg = {"task": task.NAME, "label": task.LABEL, "split": task.SPLIT, "version": VERSION, "seed": args.seed,
           "data": str(args.data), "data_sha256": sha256(args.data), "dataset_items": len(all_items), "n_items": len(items),
           "condition": "MMAD-ToM with larger models, Phase 0 + 5 rounds (R1/R3/R5 peer rounds with PeerToM, R2/R4 area-chair rounds with ChairToM), 4 A100s, all models bf16",
           "s0_reused_from": str(args.reuse_s0) if args.reuse_s0 else None,
           "models": MODELS, "area_chair_precision": AREA_CHAIR_PRECISION, "reviewer_gen": REVIEWER_GEN, "area_chair_solve_gen": AC_SOLVE_GEN,
           "area_chair_guidance_gen": AC_GUIDANCE_GEN, "area_chair_guidance_resamples": GUIDANCE_RESAMPLES,
           "judge_label_gen": JUDGE_LABEL_GEN,
           "single_agent_stop": {"S0": ctx.P.s0_stop, "AC0": ctx.P.solve_stop},
           "compare": task.COMPARE, "scoring": task.SCORING, "format_retries": args.format_retries,
           "code_sha256": {str(f.relative_to(CODE)): sha256(f) for f in files},
           "prompts_sha256": {str(p.relative_to(PROMPTS_DIR)): sha256(p) for p in prompt_files}}
    # resume guard: a resumed run must use the same code, prompts, data and settings
    cfg_path = args.out_dir / "run_config.json"
    history = []
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        keys = ["task", "version", "seed", "data_sha256", "models", "area_chair_precision", "reviewer_gen", "area_chair_solve_gen",
                "area_chair_guidance_gen", "area_chair_guidance_resamples", "judge_label_gen", "single_agent_stop",
                "compare", "scoring", "format_retries", "code_sha256", "prompts_sha256"]
        diff = [k for k in keys if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f"run_config differs from the existing run in {diff}; refusing to mix settings in one run")
        history = old.get("invocations", [])
    cfg["invocations"] = history + [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:] if argv is None else argv,
                                     "stages": args.stages, "agents": args.agents, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}]
    cfg_path.write_text(json.dumps(cfg, indent=1))
    if args.reuse_s0:
        print(f"[reuse-s0] S0 copied from {args.reuse_s0} for {reuse_s0(ctx, records, items, args.reuse_s0)} question(s)", flush=True)

    print(f"MMAD-ToM with larger models {VERSION} | {task.LABEL} | {len(items)} questions | seed {args.seed} | out {args.out_dir}", flush=True)
    for name, unit, per_q, ready, done in PIPELINE:
        if name not in args.stages:
            continue
        t0 = time.time()
        st = run_stage(ctx, name, unit, per_q, ready, done, records, items)
        print(f"[{name}] run={st['run']} errors={st['error']} blocked={st['blocked']} ({time.time() - t0:.0f}s)", flush=True)
        write_progress(args.out_dir, records, last=name)
    if args.no_score:
        # 1 if a selected unit is still missing (failed, or blocked by an earlier failure): the job retries once, then stops
        missing = sum(1 for name, _, per_q, _, done in PIPELINE if name in args.stages for r in records
                      for a in ([None] if per_q else [x for x in AGENTS if x in args.agents]) if not done(r, a))
        if missing:
            print(f"[incomplete] {missing} unit(s) of stages {args.stages} still missing", flush=True)
        return 1 if missing else 0
    n_done = score_all(ctx, records, items)
    write_progress(args.out_dir, records, last="score")
    print(f"[score] complete records: {n_done}/{len(records)}", flush=True)
    return 0 if n_done == len(records) else 1


def write_progress(out_dir: Path, records: List[Dict], last: str) -> None:
    """progress.json: for every stage, how many questions have finished it; written after every stage."""
    done = {name: sum(all(d(r, a) for a in ([None] if per_q else AGENTS)) for r in records)
            for name, _, per_q, _, d in PIPELINE}
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "last_step": last, "questions": len(records),
            "finished_per_stage": done, "scored": sum(1 for r in records if r.get("complete")),
            "records_with_errors": sum(1 for r in records if r["errors"])}
    tmp = out_dir / "progress.json.tmp"
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(out_dir / "progress.json")
