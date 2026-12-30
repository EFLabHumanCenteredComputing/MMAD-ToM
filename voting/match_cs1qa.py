"""CS1QA: do two answers mean the same? Qwen3.5-9B, the answer-match prompt and settings of MMAD-ToM (temperature 0, no thinking).
python match_cs1qa.py --pairs cs1qa_pairs.jsonl --data <cs1qa_test_cleaned.jsonl> --out cs1qa_labels.jsonl --url http://127.0.0.1:PORT/v1
Pairs already labelled in --out are skipped, so the same command continues a run that stopped. --limit N: a short test."""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B"


def fill(t, m):
    """Fill the {{name}} placeholders."""
    for k, v in m.items():
        t = t.replace("{{" + k + "}}", v)
    return t


def label(text, finish):
    """DIFFERENT is checked first; unreadable -> None (counted as different, and reported)."""
    if finish == "length":
        return None
    if re.search(r"\bDIFFERENT\b", text, re.I):
        return False
    return True if re.search(r"\bEQUIVALENT\b", text, re.I) else None


def main():
    """Read the options and run the steps described at the top of this file."""
    import requests
    ap = argparse.ArgumentParser()
    for x in ("pairs", "data", "out"):
        ap.add_argument("--" + x, type=Path, required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tmpl = (Path(__file__).resolve().parent / "prompts" / "answer_match_user.txt").read_text(encoding="utf-8")
    rows = [json.loads(x) for x in a.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) == 1847, len(rows)
    pairs = [json.loads(x) for x in a.pairs.read_text(encoding="utf-8").splitlines() if x.strip()]
    done = set()
    if a.out.exists():
        good = []
        for x in a.out.read_text(encoding="utf-8").splitlines():
            try:
                good.append(json.loads(x))
            except ValueError:
                pass                                            # a line cut off when a job stopped
        done = {r["id"] for r in good}
        a.out.write_text("".join(json.dumps(r) + "\n" for r in good), encoding="utf-8")
    todo = [p for p in pairs if p["id"] not in done]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(pairs)} pairs, {len(done)} done, {len(todo)} to do", flush=True)
    session = requests.Session()
    session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=a.concurrency))

    def one(p):
        """Label one pair of answers."""
        q = rows[p["index"]]
        user = fill(tmpl, {"question": q["question"], "code": q["code"], "answer_1": p["a"], "answer_2": p["b"]})
        body = {"model": MODEL, "messages": [{"role": "user", "content": user}], "temperature": 0.0, "top_p": 1.0,
                "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(5):
            try:
                r = session.post(a.url.rstrip("/") + "/chat/completions", json=body, timeout=(15, 600))
                r.raise_for_status()
                c = r.json()["choices"][0]
                text = c["message"]["content"] or ""
                return {"id": p["id"], "same": label(text, c.get("finish_reason")), "text": text}
            except requests.RequestException as e:
                err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{p['id']}: {err}")

    t0, n, failed = time.time(), 0, 0
    with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            try:
                f.write(json.dumps(fut.result()) + "\n")
            except RuntimeError as e:
                failed += 1
                print("[failed]", e, flush=True)
            n += 1
            if n % 2000 == 0:
                f.flush()
                print(f"{n}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    res = [json.loads(x) for x in a.out.read_text(encoding="utf-8").splitlines()]
    print(f"labelled {len(res)}: same {sum(r['same'] is True for r in res)}, different {sum(r['same'] is False for r in res)}, "
          f"unreadable {sum(r['same'] is None for r in res)}, failed now {failed}")
    if failed:
        raise SystemExit("MATCH_INCOMPLETE: submit again")
    print("MATCH_DONE" if not a.limit else "TEST_DONE")


if __name__ == "__main__":
    main()
