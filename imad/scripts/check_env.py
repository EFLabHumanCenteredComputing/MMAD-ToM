"""Test of the text features and the classifier on made-up replies (about a minute, no language model)."""

from pathlib import Path
import random
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import common as c  # noqa: E402
import gate as g  # noqa: E402

items = c.load_items("pubmedqa")[0][:200]
rng, recs = random.Random(0), []
for it in items:
    ok = rng.random() < 0.6
    conf = min(1.0, max(0.0, rng.gauss(0.85 if ok else 0.6, 0.1)))
    recs.append({"index": it.index, "format_ok": True, "correct": ok, "answer": "yes", "parsed": {
        "initial_reasoning": it.row["context"][:400], "counter_reasoning": "However, this might be wrong. " + it.question,
        "final_answer": "yes", "initial_confidence": conf, "alternative_confidence": 1 - conf, "final_confidence": conf}})
questions = {it.index: it.question for it in items}
f = g.features(questions[0], recs[0]["parsed"])
assert len(f) == 41 and None not in f, f
assert f[g.CONF] == recs[0]["parsed"]["initial_confidence"], "confidence column"
assert f[g.FEATURE_NAMES.index("NegativeReason_HedgeCount")] >= 1 and f[g.FEATURE_NAMES.index("NegativeReason_contrast")] >= 1
with tempfile.TemporaryDirectory() as tmp:
    a, b = (g.train(recs, questions, Path(tmp) / x, "M") for x in "ab")
    assert a == b, "training twice gave different results"
    recs[0]["parsed"]["counter_reasoning"] = None
    recs[1]["answer"] = None
    d = g.decide(recs, questions, Path(tmp) / "a")["questions"]
assert len(d) == 200 and len(d["0"]["features_set_to_training_average"]) == 9 and not d["1"]["debate"]
assert all(0 <= q["score"] <= 1 for q in d.values())
print(f"[env] ok: 41 features, classifier trains and decides (AUC on made-up data {a['held_out_roc_auc']:.2f})")
