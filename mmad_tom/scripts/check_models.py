"""Check that the five models (3 reviewers, the area chair, the CS1QA judge) are in the Hugging Face cache (HF_HOME) before any GPU work. Jobs run offline
(HF_HUB_OFFLINE=1), so a missing model makes its vLLM server fail at startup. No download, no network.

    python3 scripts/check_models.py          # exit 1 and list the missing models; download them on a login node:
                                             # bash scripts/download_models.sh
"""

import os
import sys

MODELS = ["mistralai/Mistral-7B-Instruct-v0.3", "microsoft/Phi-4-mini-instruct", "Qwen/Qwen2.5-7B-Instruct",
          "google/gemma-3-27b-it", "Qwen/Qwen3.5-9B"]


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
    if missing:
        print(f"[models] {len(missing)} model(s) missing or incomplete in the cache; run on a login node: "
              "export HF_HOME=$SCRATCH/.cache/huggingface && bash scripts/download_models.sh")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
