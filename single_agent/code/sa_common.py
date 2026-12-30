"""Answer extraction, prompt rendering and data loading for the single-agent prompt format (Reasoning / Initial answer /
Reflection / Final answer).
"""

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

VALID_LABELS = list("ABCDE")
ALL_LETTERS = "ABCDEFGHIJ"
FINAL_ANSWER = re.compile(r'final\s*answer\s*:\s*(.+)', re.IGNORECASE)
NUMBER_TOKEN = re.compile(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
CHOICE_LINE = re.compile(r'^([A-J])\.\s*\{\{choice_[A-J]\}\}\s*$')
KNOWN_PLACEHOLDERS = ["{{question}}"] + ["{{choice_%s}}" % c for c in ALL_LETTERS]
FINAL_ANSWER_RE = re.compile(r"#{0,6}\s*final answer\s*:?\s*(.*)", re.IGNORECASE | re.DOTALL)
INCORRECT_RE = re.compile(r"\bINCORRECT\b", re.IGNORECASE)
CORRECT_RE = re.compile(r"\bCORRECT\b", re.IGNORECASE)


def read_json(path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    """Read a file with one JSON object per line."""
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def number(text):
    """A number as Decimal (currency signs and thousands separators removed); None if it is not one number."""
    if text is None:
        return None
    cleaned = str(text).strip().replace("\u2212", "-")
    cleaned = re.sub(r"^([+-]?)\s*[$\u00a3\u20ac\u00a5]\s*", r"\1", cleaned)
    if "," in cleaned:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", cleaned):
            return None
        cleaned = cleaned.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", cleaned):
        return None
    try:
        value = Decimal(cleaned)
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def load_mmlupro(path):
    """Load MMLU-Pro and bring every row to the same fields."""
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError("MMLU-Pro data must be a JSON array")
    converted = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"MMLU-Pro row {index}: expected an object")
        if "options" in row:
            options, answer = row["options"], row.get("answer")
        else:
            choices = row.get("choices")
            if not isinstance(choices, dict):
                raise ValueError(f"MMLU-Pro row {index}: missing options/choices")
            options, answer = choices.get("text"), row.get("answerKey")
            labels = choices.get("label")
            if not isinstance(options, list) or labels != list("ABCDEFGHIJ"[:len(options)]):
                raise ValueError(f"MMLU-Pro row {index}: labels must be consecutive A through the last option")
        if (not isinstance(options, list) or not 1 <= len(options) <= 10
                or not all(isinstance(option, str) for option in options)):
            raise ValueError(f"MMLU-Pro row {index}: expected 1 to 10 text options")
        if not isinstance(answer, str) or answer not in list("ABCDEFGHIJ"[:len(options)]):
            raise ValueError(f"MMLU-Pro row {index}: answer is not a valid option label")
        converted.append({**row, "options": list(options), "answer": answer})
    return converted


def fill(template, mapping):
    """Fill the {{name}} placeholders; an unfilled one is an error."""
    text = template
    for key, value in mapping.items():
        text = text.replace("{{" + key + "}}", value)
    if re.search(r"\{\{.*?\}\}", text):
        raise ValueError("Unresolved placeholder in prompt")
    return text


def extract_verdict(text):
    """CORRECT -> True, INCORRECT -> False."""
    stripped = text.strip()
    # Check INCORRECT first: "CORRECT" is a substring of "INCORRECT".
    if INCORRECT_RE.search(stripped):
        return False
    if CORRECT_RE.search(stripped):
        return True
    raise ValueError("Judge output was neither CORRECT nor INCORRECT: " + stripped[:200])


def extract_cs1qa_answer(text):
    """The text of the last "Final answer" section."""
    matches = list(FINAL_ANSWER_RE.finditer(text))
    if not matches:
        raise ValueError("No 'Final answer:' section found in model output")
    answer = matches[-1].group(1).strip()
    if not answer:
        raise ValueError("Empty final answer")
    return answer


def last_number_in(text):
    """The last number in a text; None if there is none."""
    matches = NUMBER_TOKEN.findall(text)
    return number(matches[-1]) if matches else None


def format_ok(raw_text):
    """All four required field labels present, in order."""
    labels = ["reasoning", "initial answer", "reflection", "final answer"]
    lowered = raw_text.lower()
    positions = [lowered.find(l) for l in labels]
    return all(p != -1 for p in positions) and positions == sorted(positions)


def extract_gsm8k_answer(raw_text):
    """Return (value: Decimal|None, method: str)."""
    matches = FINAL_ANSWER.findall(raw_text)
    if matches:
        candidate = matches[-1].strip()
        direct = number(candidate)
        if direct is not None:
            return direct, "final_answer_line_direct"
        salvaged = last_number_in(candidate)
        if salvaged is not None:
            return salvaged, "final_answer_line_last_number"
    salvaged = last_number_in(raw_text)
    if salvaged is not None:
        return salvaged, "raw_text_last_number"
    return None, "no_number_found"


def letters_in(text, valid):
    """The valid option letters that stand alone in a text."""
    found = []
    for m in re.finditer(r'(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])', text):
        if m.group(1) in valid:
            found.append(m.group(1))
    return found


def extract_choice_answer(raw_text, valid):
    """Return (letter: str|None, method: str)."""
    matches = FINAL_ANSWER.findall(raw_text)
    if matches:
        candidate = matches[-1].strip().upper()
        if candidate in valid:
            return candidate, "final_answer_line_direct"
        hits = letters_in(candidate, valid)
        if hits:
            return hits[-1], "final_answer_line_scan"
    hits = letters_in(raw_text, valid)
    if hits:
        return hits[-1], "raw_text_last_letter"
    return None, "no_letter_found"


def render_mmlupro_prompt(template, row):
    """Fill the MMLU-Pro prompt; lines of unused options are removed."""
    options = row["options"]
    valid = ALL_LETTERS[:len(options)]
    prompt = template.replace("{{question}}", row["question"])
    out_lines = []
    for line in prompt.split("\n"):
        m = CHOICE_LINE.match(line)
        if m:
            letter = m.group(1)
            idx = ord(letter) - ord("A")
            if idx < len(options):
                out_lines.append("{}. {}".format(letter, options[idx]))
            # else: drop this unused choice line entirely
        else:
            out_lines.append(line)
    return "\n".join(out_lines), valid


def render_commonsenseqa_prompt(template, row):
    """Fill the CommonsenseQA prompt."""
    prompt = template.replace("{{question}}", row["question"])
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    choice_map = dict(zip(labels, texts))
    for letter in VALID_LABELS:
        prompt = prompt.replace("{{choice_%s}}" % letter, choice_map.get(letter, ""))
    return prompt


def render_objective_prompt(dataset, template, row):
    """(prompt, valid option letters) of a question of an exact-match benchmark."""
    if dataset == "gsm8k":
        return template.replace("{{question}}", row["question"]), None
    if dataset == "commonsenseqa":
        return render_commonsenseqa_prompt(template, row), VALID_LABELS
    return render_mmlupro_prompt(template, row)
