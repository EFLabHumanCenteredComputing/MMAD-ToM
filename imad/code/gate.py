"""Steps 2-3 of iMAD: 41 features and the debate-decision classifier (paper, Section 4 and Appendices A.2 and C.3).

Model and loss are the authors' files (code/official, from github.com/Fanwei100/iMAD, unchanged). One classifier per language
model, trained on that model's own self-critique replies to PubMedQA; no evaluation data is used.
A feature whose text or confidence could not be read gets the training average of that feature (a neutral value).
"""

import random

import joblib
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "official"))
from Losses import FocusCalLoss  # noqa: E402
from Model import MLP2Head  # noqa: E402

from common import load_json, save_json
from feature_extractor import FEATURE_NAMES, extract_features

SEED = 42                                  # classifier training only (random_state of the authors' DataLoader.py)
PAPER_TAU = 0.7
HP = {"nlayers": 6, "hidden_dim": 200, "dropout_rate": 0.2, "use_batchnorm": True}              # paper, Section 5
LOSS = {"alpha_pos": 1.0, "alpha_neg": 2.0, "gamma": 2.0, "tau": PAPER_TAU, "lambda_cp": 6, "mu_ece": 5, "n_bins": 15}
EPOCHS, LR, BATCH = 50, 0.001, 64
BLOCK = ["SyntacticDepth", "flesch_reading_ease", "coleman_liau_index", "num_nouns", "num_verbs", "num_adjs",
         "HedgeCount", "CertaintyCount", "contrast"]
CONF = FEATURE_NAMES.index("InitialConfidence")


def features(question: str, p: dict) -> list:
    """The 41 features in the fixed order; None where the reply had no readable value."""
    f = extract_features(question, p["final_answer"] or "", p["initial_reasoning"] or "", p["initial_confidence"] or 0.0,
                         p["counter_reasoning"] or "", p["alternative_confidence"] or 0.0, p["final_confidence"] or 0.0)
    unread = []
    if p["initial_reasoning"] is None:
        unread += ["InitialReason_" + b for b in BLOCK]
    if p["counter_reasoning"] is None:
        unread += ["NegativeReason_" + b for b in BLOCK]
    for key, name in (("initial_confidence", "InitialConfidence"), ("alternative_confidence", "NegativeConfidence"),
                      ("final_confidence", "FinalConfidence"), ("final_answer", "AnswerToken")):
        if p[key] is None:
            unread.append(name)
    return [None if n in unread else f[n] for n in FEATURE_NAMES]


def new_model():
    """A new classifier network with the settings of this file."""
    return MLP2Head(input_dim=len(FEATURE_NAMES), confidencecolumnIndex=CONF, **HP)


def scores(model, x) -> np.ndarray:
    """All questions in one batch, as in the authors' code: Model.py rescales the confidence within the batch."""
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32))[0].view(-1).numpy()


def choose_threshold(y, p):
    """Threshold with the best macro F1 on the held-out PubMedQA part (search of the authors' Classfier.py: 0.10-0.89).
    Ties go to the value closest to the paper's 0.7."""
    from sklearn.metrics import f1_score
    grid = [round(0.10 + 0.01 * i, 2) for i in range(80)]
    f1 = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    best = max(f1)
    return min((t for t, v in zip(grid, f1) if v >= best - 1e-12), key=lambda t: abs(t - PAPER_TAU)), best


def train(records: list, questions: dict, out: Path, agent: str) -> dict:
    """Train the classifier, choose its threshold on the held-out part, and save both."""
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    used = [r for r in records if r["format_ok"]]
    x = np.array([features(questions[r["index"]], r["parsed"]) for r in used], dtype=np.float64)
    y = np.array([int(r["correct"]) for r in used])
    xa, xb, ya, yb = train_test_split(x, y, stratify=y, random_state=SEED, test_size=0.2)
    scaler = StandardScaler().fit(xa)
    xa, xb = scaler.transform(xa), scaler.transform(xb)
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = new_model()
    loss_fn, opt = FocusCalLoss(**LOSS), torch.optim.Adam(model.parameters(), lr=LR)
    data = torch.utils.data.TensorDataset(torch.tensor(xa, dtype=torch.float32), torch.tensor(ya))
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, shuffle=True, drop_last=len(data) % BATCH == 1,
                                         generator=torch.Generator().manual_seed(SEED))
    model.train()
    history = []
    for _ in range(EPOCHS):
        total = []
        for bx, by in loader:
            loss = loss_fn(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total.append(loss.item())
        history.append(float(np.mean(total)))
    p = scores(model, xb)
    tau, f1 = choose_threshold(yb, p)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "classifier.pt")
    joblib.dump(scaler, out / "scaler.joblib")
    info = {"agent": agent, "replies": len(records), "replies_used": len(used), "train": len(ya), "held_out": len(yb),
            "correct_in_train": int(ya.sum()), "correct_in_held_out": int(yb.sum()), "threshold": tau,
            "held_out_macro_f1_at_threshold": f1, "paper_threshold": PAPER_TAU,
            "held_out_macro_f1_at_0.7": f1_score(yb, (p >= PAPER_TAU).astype(int), average="macro", zero_division=0),
            "held_out_roc_auc": float(roc_auc_score(yb, p)), "held_out_debate_rate": float((p < tau).mean()),
            "held_out_debate_rate_at_0.7": float((p < PAPER_TAU).mean()), "model": HP, "loss": LOSS, "epochs": EPOCHS,
            "learning_rate": LR, "batch_size": BATCH, "seed": SEED, "features": FEATURE_NAMES, "loss_per_epoch": history}
    save_json(out / "training.json", info)
    return info


def decide(records: list, questions: dict, folder: Path) -> dict:
    """Debate decision for every question of one run: debate when score < threshold."""
    info = load_json(folder / "training.json")
    scaler = joblib.load(folder / "scaler.joblib")
    model = new_model()
    model.load_state_dict(torch.load(folder / "classifier.pt", map_location="cpu", weights_only=True))
    rows, unread = [], {}
    for r in records:
        f = features(questions[r["index"]], r["parsed"])
        if None in f:
            unread[r["index"]] = [n for n, v in zip(FEATURE_NAMES, f) if v is None]
        rows.append([m if v is None else v for v, m in zip(f, scaler.mean_)])
    p = scores(model, scaler.transform(np.array(rows, dtype=np.float64)))
    tau = info["threshold"]
    return {"threshold": tau, "questions": {str(r["index"]): {
        "score": float(s), "features": f, "features_set_to_training_average": unread.get(r["index"], []),
        "debate": bool(s < tau) and r["answer"] is not None, "debate_at_0.7": bool(s < PAPER_TAU) and r["answer"] is not None}
        for r, s, f in zip(records, p, rows)}}
