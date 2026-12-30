#!/bin/bash
# Once, on the login node (it needs the internet): a Python environment for iMAD, separate
# from the vLLM environment. It only installs packages; the tests run inside the training job.
#   bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SCRATCH="${SCRATCH:-$HOME/scratch}"
IMAD_VENV="${IMAD_VENV:-$SCRATCH/venvs/imad}"
export TMPDIR="$SCRATCH/tmp/imad" PIP_NO_CACHE_DIR=1     # no copy of the downloads is kept
mkdir -p "$TMPDIR" "$(dirname "$IMAD_VENV")"
command -v module >/dev/null 2>&1 && module load python-v3.12
[ -x "$IMAD_VENV/bin/python" ] || python3 -m venv "$IMAD_VENV"
"$IMAD_VENV/bin/python" -m pip install -q -r requirements.txt
# this Python does not find the system certificates, so use the ones installed with the packages
export SSL_CERT_FILE="$("$IMAD_VENV/bin/python" -m certifi)"
"$IMAD_VENV/bin/python" -m nltk.downloader -q -d "$IMAD_VENV/nltk_data" cmudict
[ -e "$IMAD_VENV/nltk_data/corpora/cmudict.zip" ] || [ -d "$IMAD_VENV/nltk_data/corpora/cmudict" ] || { echo "[error] cmudict was not downloaded"; exit 1; }
echo "SETUP_DONE $IMAD_VENV"
