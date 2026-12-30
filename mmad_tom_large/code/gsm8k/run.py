"""Run MMAD-ToM with larger models on GSM8K.

    python code/gsm8k/run.py --endpoints endpoints.json --out-dir runs/gsm8k --ids 0,1,2
    python code/gsm8k/run.py --backend mock --limit 5 --out-dir /tmp/mmad_mock_gsm8k     # offline, no models

Options: python code/gsm8k/run.py --help (the pipeline itself is code/mmad/pipeline.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/ on the import path

from mmad import pipeline           # noqa: E402
from gsm8k import task                 # noqa: E402

if __name__ == "__main__":
    sys.exit(pipeline.main(task))
