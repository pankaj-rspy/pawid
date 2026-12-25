#!/usr/bin/env bash
# Needs: competition joined on kaggle.com, and a Kaggle API token set up.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=$(command -v python3); [[ -f local.mk ]] && . ./local.mk
"$(dirname "$PYTHON")/kaggle" competitions download -c petfinder-ai-fur-good -p data
unzip -q -n data/petfinder-ai-fur-good.zip -d data
