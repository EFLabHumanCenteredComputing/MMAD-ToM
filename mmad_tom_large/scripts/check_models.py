"""Check that the five models are on disk before any GPU work: the 3 larger reviewers and the CS1QA judge in the
Hugging Face cache (HF_HOME), the area chair (Llama-3.3-70B-Instruct) in AREA_CHAIR_DIR (downloaded without its
original/ copy). Jobs run offline (HF_HUB_OFFLINE=1), so a missing model makes its vLLM server fail at startup.
No download, no network.

    python3 scripts/check_models.py          # exit 1 and list the missing models; download them on a login node:
                                             # bash scripts/download_models.sh
"""

import json
import os
import sys

MODELS = ["mistralai/Mistral-Small-24B-Instruct-2501", "microsoft/phi-4", "Qwen/Qwen2.5-32B-Instruct",
          "Qwen/Qwen3.5-9B"]
AREA_CHAIR = "meta-llama/Llama-3.3-70B-Instruct"


def area_chair_dir() -> str:
    """The folder of the area-chair model (AREA_CHAIR_DIR, or the default below SCRATCH)."""
    return os.environ.get("AREA_CHAIR_DIR") or os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~/scratch")), "models", "Llama-3.3-70B-Instruct")


def check_area_chair(path: str):
    """config.json, the tokenizer, and every weight file named in model.safetensors.index.json (complete, not partial)."""
    need = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(path, f))]
    if missing:
        return False, f"(missing {missing} in {path})"
    index = json.load(open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    absent = [s for s in shards if not os.path.exists(os.path.join(path, s))]
    if absent:
        return False, f"({len(absent)} of {len(shards)} weight files missing in {path}, e.g. {absent[:2]})"
    return True, f"({len(shards)} weight files in {path})"


def main() -> int:
    """Read the options and run the steps described at the top of this file."""
    from huggingface_hub import snapshot_download
    print(f"[models] HF_HOME={os.environ.get('HF_HOME', '(not set: ~/.cache/huggingface)')}")
    missing = []
    for m in MODELS:
        why = ""
        try:
            path = snapshot_download(m, local_files_only=True)
            ok = any(f.endswith(".safetensors") for f in os.listdir(path)) and os.path.exists(os.path.join(path, "config.json"))
            why = "" if ok else f"(no config.json or *.safetensors in {path})"
        except Exception as e:  # noqa: BLE001  (not in the cache, or refs/main missing)
            ok = False
            why = f"({type(e).__name__}: {str(e).splitlines()[0][:160]})"
        print(f"[models] {'ok     ' if ok else 'MISSING'} {m} {why}".rstrip())
        if not ok:
            missing.append(m)
    ok, why = check_area_chair(area_chair_dir())
    print(f"[models] {'ok     ' if ok else 'MISSING'} {AREA_CHAIR} {why}")
    if not ok:
        missing.append(AREA_CHAIR)
    if missing:
        print(f"[models] {len(missing)} model(s) missing or incomplete; run on a login node: "
              "export HF_HOME=$SCRATCH/.cache/huggingface && bash scripts/download_models.sh")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
