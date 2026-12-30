"""Shared parts of the iMAD baseline: models, seeds, data, prompts, answer parsing and the model client.

Answers are compared with the gold answers by the functions of the single-agent baseline (code/sa_common.py).
"""

import hashlib
import json
from pathlib import Path
import re
import sys
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sa_common as sa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODELS = {"M": "mistralai/Mistral-7B-Instruct-v0.3", "P": "microsoft/Phi-4-mini-instruct", "Q": "Qwen/Qwen2.5-7B-Instruct"}
GRADER = "Qwen/Qwen3.5-9B"
BENCH = {"gsm8k": ("GSM8K_test_1319.json", 1319), "commonsenseqa": ("CommonsenseQA_validation_1221.json", 1221),
         "cs1qa": ("CS1QA_cleaned_subset_1847.jsonl", 1847), "mmlupro": ("MMLUPro_test_12032_with_category.json", 12032),
         "pubmedqa": ("pubmedqa_full1000.json", 1000)}        # pubmedqa: classifier training only
TEMPERATURE, TOP_P, MAX_TOKENS = 0.3, 0.9, 2048                 # the paper uses temperature 0 and 512 tokens
MAX_ROUNDS = 5                                                  # paper, Appendix A.1


def sha(data) -> str:
    """sha256 of a text or of bytes."""
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def request_seed(*parts) -> int:
    """Fixed sampling seed of one call."""
    return int(sha("|".join(map(str, parts)))[:8], 16) % (2 ** 31)


def save_json(path: Path, value) -> None:
    """Write a JSON file in one step, so an interrupted job leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ data and tasks

class Item:
    """One question: text shown to the agents, valid answers and gold answer."""

    def __init__(self, bench, index, row):
        self.bench, self.index, self.row = bench, index, row
        self.qid = f"{bench}:{index}"
        self.question = row["question"]
        self.options = None                       # {letter: text} for multiple choice
        if bench == "gsm8k":
            self.gold = canonical_number(sa.number(row["answer"].rsplit("####", 1)[-1].strip()))
        elif bench == "commonsenseqa":
            self.options = dict(zip(row["choices"]["label"], row["choices"]["text"]))
            self.gold = row["answerKey"]
        elif bench == "mmlupro":
            self.options = dict(zip("ABCDEFGHIJ", row["options"]))
            self.gold = row["answer"]
        elif bench == "cs1qa":
            self.gold = row["answer"]             # reference answer, graded by the CS1QA judge
        else:
            self.gold = row["final_decision"].strip().lower()

    def block(self) -> str:
        """The question as shown in the prompts, with its options, code or context."""
        if self.options:
            return f"Question: {self.question}\n\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in self.options.items())
        if self.bench == "cs1qa":
            return f"Question: {self.question}\n\nCode:\n{self.row.get('code') or ''}"
        if self.bench == "pubmedqa":
            return f"Context: {self.row['context']}\n\nQuestion: {self.question}\n\nOptions:\nyes\nno\nmaybe"
        return f"Question: {self.question}"


TASK = {"gsm8k": "Solve the math word problem.", "commonsenseqa": "Answer the multiple-choice question.",
        "mmlupro": "Answer the multiple-choice question.",
        "cs1qa": "Answer the programming question using the code.",
        "pubmedqa": "Answer the multiple-choice question using the context."}
REASONING_HINT = {"gsm8k": "Write out every calculation and its result.",
                  "cs1qa": "Refer to the relevant parts of the code."}
ANSWER_FORMAT = {"gsm8k": "only the final number", "commonsenseqa": "only the option letter", "mmlupro": "only the option letter",
                 "cs1qa": "a concise, self-contained answer to the question", "pubmedqa": "only yes, no or maybe"}


def load_items(bench, data_dir=None):
    """The questions of one benchmark and the path of its data file."""
    path = Path(data_dir or REPO / "data") / BENCH[bench][0]
    if bench == "cs1qa":
        rows = sa.read_jsonl(path)
    elif bench == "mmlupro":
        rows = sa.load_mmlupro(path)
    else:
        rows = sa.read_json(path)
    if len(rows) != BENCH[bench][1]:
        raise SystemExit(f"{path}: {len(rows)} questions, expected {BENCH[bench][1]}")
    return [Item(bench, i, r) for i, r in enumerate(rows)], path


def prompt_template(name) -> str:
    """The text of a prompt file."""
    return (REPO / "prompts" / f"{name}.txt").read_text(encoding="utf-8").replace("\r\n", "\n").strip()


def fill(template: str, **values) -> str:
    """Replace {NAME} in one pass, so text inside a question or a message is never substituted again."""
    missing = []

    def sub(m):
        if m.group(1) not in values:
            missing.append(m.group(1))
            return m.group(0)
        return str(values[m.group(1)])
    out = re.sub(r"\{([A-Z][A-Z0-9_]*)\}", sub, template)
    if missing:
        raise ValueError(f"unfilled placeholders: {missing}")
    return out


# ------------------------------------------------------------------------------------------------ answers

def canonical_number(d):
    """Decimal -> plain text, so that 18, 18.0 and 18.00 are the same answer."""
    if d is None:
        return None
    s = format(d, "f")
    s = s.rstrip("0").rstrip(".") if "." in s else s
    return "0" if s in ("", "-0") else s


def strip_marks(text: str) -> str:
    """Remove Markdown marks, quotes and spaces around a text."""
    return text.strip().strip("*_`\"' \t\n").strip()


def parse_answer(item: Item, text):
    """The answer in the text of an answer field, in canonical form, or None when there is no readable answer."""
    if text is None:
        return None
    if item.bench == "cs1qa":                                         # free text; names such as __init__ are kept
        text = re.sub(r"^\s*\*{2,}\s*|\s*\*{2,}\s*$", "", str(text)).strip()
        return None if text.lower().strip(" .<>") in ("", ANSWER_FORMAT["cs1qa"]) else text
    text = strip_marks(str(text))
    if not text or re.fullmatch(r"<.*>|\{.*\}", text):
        return None
    line = strip_marks(text.split("\n")[0])
    if item.bench == "gsm8k":
        value = sa.number(line.rstrip("."))
        return canonical_number(value if value is not None else sa.last_number_in(line))
    if item.bench == "pubmedqa":
        m = re.match(r"\W*(yes|no|maybe)\b", line, re.IGNORECASE)
        return m.group(1).lower() if m else None
    valid = list(item.options)
    m = re.match(r"^\(?([A-J])(?:$|[).:,\]*])", line)                   # "B", "B.", "(B) text", "B: text"
    if m and m.group(1) in valid:
        return m.group(1)
    if m is None and re.match(r"^\(?([a-j])\)?\.?$", line) and line.strip("().").upper() in valid:
        return line.strip("().").upper()
    same = [k for k, v in item.options.items() if v.strip().lower() == line.lower().rstrip(".")]
    if len(same) == 1:                                                # the option's text instead of its letter
        return same[0]
    hits = set(sa.letters_in(re.sub(r"\b[AI] (?=[a-z])", " ", line), valid))      # not the words "A" and "I"
    return hits.pop() if len(hits) == 1 else None


def is_correct(item: Item, answer):
    """True/False; None = waits for the CS1QA judge."""
    if answer is None:
        return False
    return None if item.bench == "cs1qa" else answer == item.gold


# ------------------------------------------------------------------------------------------------ model calls

class TooLong(Exception):
    """Prompt + max_tokens do not fit in the model's context."""


class Client:
    """OpenAI-compatible chat client; one user message per call, a fixed seed per call."""

    def __init__(self, base_url, timeout=900, retries=4):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout, self.retries = timeout, retries

    def complete(self, model, prompt, seed=None, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, extra=None):
        """Send one chat request and return the reply; temporary failures are retried."""
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                   "temperature": temperature, "top_p": top_p, "stream": False, **(extra or {})}
        if seed is not None:
            payload["seed"] = seed
        last = None
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(self.url, json=payload, timeout=(15, self.timeout))
            except (requests.Timeout, requests.ConnectionError) as e:
                last = type(e).__name__
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code >= 400:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (408, 429) or r.status_code >= 500:
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if r.status_code == 400 and re.search(r"context length|maximum.{0,40}tokens|too long|longer than", r.text, re.I):
                    raise TooLong(last)
                raise RuntimeError(last)
            data = r.json()
            choice = data["choices"][0]
            return {"text": choice["message"]["content"] or "", "finish_reason": choice.get("finish_reason"),
                    "usage": {k: (data.get("usage") or {}).get(k) for k in ("prompt_tokens", "completion_tokens")}}
        raise RuntimeError(f"no reply from the model server ({last})")
