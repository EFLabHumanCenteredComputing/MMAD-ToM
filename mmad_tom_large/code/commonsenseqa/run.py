"""Run MMAD-ToM with larger models on CommonsenseQA.

    python code/commonsenseqa/run.py --endpoints endpoints.json --out-dir runs/commonsenseqa --ids 0,1,2
    python code/commonsenseqa/run.py --backend mock --limit 5 --out-dir /tmp/mmad_mock_commonsenseqa     # offline, no models

Options: python code/commonsenseqa/run.py --help (the pipeline itself is code/mmad/pipeline.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/ on the import path

from mmad import pipeline           # noqa: E402
from commonsenseqa import task                 # noqa: E402

if __name__ == "__main__":
    sys.exit(pipeline.main(task))
