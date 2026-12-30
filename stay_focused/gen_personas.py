"""Generate the three personas of every question with Qwen2-7B (temperature 0.3), one after the other, so that each new
persona complements the ones before it. A reply without a valid persona is asked again; if every attempt fails, a
fixed general persona is used and counted as a fallback. Existing files are skipped.

  python gen_personas.py --dataset gsm8k --ports qwen2-7b=8000

Writes <PERSONA_DIR>/<dataset>/<index:06d>.json, read by run_debate.py.
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from pathlib import Path

from common import DATASETS, INSTRUCTIONS, PERSONA_DIR, ChatClient, load_dataset, parse_ports, save_json

HEADER = ("When faced with a task, begin by identifying the participants who will contribute to solving the task. "
          "Provide role and description of the participants, describing their expertise or needs, formatted using the provided JSON schema. "
          "Generate one participant at a time, complementing the existing participants to foster a rich discussion.\n\n")
EXAMPLES = """Example 1:
Task: Explain the basics of machine learning to high school students.
New Participant:
{"role": "Educator", "description": "An experienced teacher who simplifies complex topics for teenagers."}

Example 2:
Task: Develop a new mobile app for tracking daily exercise.
Already Generated Participants:
{"role": "Fitness Coach", "description": "A person that has high knowledge about sports and fitness."}
New Participant:
{"role": "Software Developer", "description": "A creative developer with experience in mobile applications and user interface design."}

Example 3:
Task: Write a guide on how to cook Italian food for beginners.
Already Generated Participants:
{"role": "Italian Native", "description": "An average home cook that lived in italy for 30 years."}
{"role": "Food Scientist", "description": "An educated scientist that knows which flavor combinations result in the best taste."}
New Participant:
{"role": "Chef", "description": "A professional chef specializing in Italian cuisine who enjoys teaching cooking techniques."}

"""
FALLBACK = [
    {"role": "Analytical Solver", "description": "A careful problem solver who works through each step methodically."},
    {"role": "Skeptical Reviewer", "description": "A critical thinker who double-checks reasoning and calculations."},
    {"role": "Domain Generalist", "description": "A broadly knowledgeable person who relates the problem to everyday experience."},
]
JSON_OBJ = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_persona(text):
    """Read the first valid persona (role and description) in a reply; None if there is none."""
    for m in JSON_OBJ.findall(text):
        try:
            obj = json.loads(m)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("role"), str) and isinstance(obj.get("description"), str):
            return {"role": obj["role"].strip(), "description": obj["description"].strip()}
    return None


def build_prompt(dataset, question, existing):
    """Prompt that asks for the next persona, given those generated so far."""
    prompt = HEADER + EXAMPLES + "Now generate a participant to discuss the following task:\n"
    prompt += f"Task: {INSTRUCTIONS[dataset]}\nInput: {question}\n"
    prompt += "Please use the follow the examples to generate a useful persona for the task!\nOnly answer with the JSON for the next persona!\n"
    if existing:
        prompt += "Already Generated Participants:\n" + "\n".join(json.dumps(p) for p in existing) + "\n"
    return prompt


def make_personas(item, dataset, client, args):
    """Generate the personas of one question."""
    personas, fallbacks = [], 0
    for step in range(args.agents):
        persona = None
        for attempt in range(args.parse_retries):
            text = client.complete(args.model, build_prompt(dataset, item["question"], personas),
                                   args.max_tokens, args.temperature, args.top_p, seed=args.seed + item["index"] * 10 + step + attempt * 1000)
            persona = parse_persona(text)
            if persona:
                break
        if persona is None:
            persona, fallbacks = FALLBACK[step % len(FALLBACK)], fallbacks + 1
        personas.append(persona)
    return {"index": item["index"], "personas": personas, "fallbacks": fallbacks}


def main():
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", default=str(PERSONA_DIR))
    ap.add_argument("--ports", default="qwen2-7b=8000")
    ap.add_argument("--model", default="qwen2-7b")
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--parse-retries", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    out_dir = Path(args.out) / args.dataset
    items = [i for i in load_dataset(args.dataset, args.limit) if not (out_dir / f"{i['index']:06d}.json").exists()]
    client = ChatClient(parse_ports(args.ports))
    done = failed = 0
    with ThreadPoolExecutor(args.concurrency) as pool:
        futures = {pool.submit(make_personas, i, args.dataset, client, args): i for i in items}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as exc:
                failed += 1
                print(f"index {futures[fut]['index']}: {exc}", file=sys.stderr, flush=True)
                continue
            save_json(out_dir / f"{rec['index']:06d}.json", rec)
            done += 1
            if done % 50 == 0:
                print(f"personas {args.dataset} {done}/{len(items)}", flush=True)
    print(f"personas {args.dataset} done={done} failed={failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
