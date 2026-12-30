"""Does an area-chair guidance text contain the area chair's own answer? A measurement only: the guidance is delivered as
written. GSM8K: the answer number appears; CommonsenseQA / MMLU-Pro: the answer letter appears as an option reference
("option B", "(B)", "B.") or the option text appears; CS1QA: 8 consecutive words of the answer appear.
"""

import re
from typing import Dict, Optional


def _words(t):
    """Lower-case words of a text."""
    return re.findall(r"[a-z0-9_]+", (t or "").lower())


def leaked(task: str, guidance: Optional[str], reference: Optional[str], item_choices: Optional[Dict[str, str]] = None) -> bool:
    """True if the guidance contains the reference answer (rules per benchmark: see the top of this file)."""
    if reference is None or not guidance:
        return False
    g = guidance
    if task == "gsm8k":
        nums = {n.replace(",", "").rstrip(".") for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", g.replace("$", ""))}
        try:
            return any(abs(float(n) - float(reference)) < 1e-9 for n in nums if n not in ("", "-"))
        except ValueError:
            return False
    if task in ("csqa", "mmlupro"):
        letter = re.search(rf"(?:\b(?:options?|choices?|answers?|letters?)\s*:?\s*\(?{reference}\)?(?![A-Za-z0-9])"
                           rf"|\({reference}\)|(?<![A-Za-z0-9]){reference}[.)](?=\s|$))", g)
        text = (item_choices or {}).get(reference)
        return bool(letter) or bool(text and re.search(rf"(?<![A-Za-z0-9]){re.escape(text)}(?![A-Za-z0-9])", g, re.I))
    ref, gw = _words(reference), " " + " ".join(_words(g)) + " "
    return any(" " + " ".join(ref[i:i + 8]) + " " in gw for i in range(max(0, len(ref) - 7)))


def item_choices(task: str, item: Dict) -> Optional[Dict[str, str]]:
    """The options of a multiple-choice question as {letter: text}; None for the other benchmarks."""
    if task == "csqa":
        return item.get("choices")
    if task == "mmlupro":
        return dict(zip(item["letters"], item["options"]))
    return None
