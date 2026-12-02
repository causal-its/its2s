#!/usr/bin/env bash
# Execute every tutorial notebook in understanding_its2s/ with outputs stored in place.
# Run from the repo root.
#
# Prerequisites (either documented setup path):
#   conda env create -f environment.yml && conda activate its2s
#   ...or, in a venv:  pip install -e ".[tutorials]"
set -euo pipefail

TUTORIALS="understanding_its2s"

cd "$TUTORIALS"

for nb in \
    step6_full_workflow.ipynb; do
    echo "Executing $nb ..."
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 "$nb"
done

echo ""
echo "All notebooks executed. Stage changes with:"
echo "  git add understanding_its2s/*.ipynb"
