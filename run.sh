#!/usr/bin/env bash
# One command: installs what's needed (first time only) and runs the checker
# on the VizExperts data in data/AI_sample_CAD. Results go to output/.
set -e
cd "$(dirname "$0")"

if [ ! -d venv ]; then
  echo "Setting up Python environment (first run only)..."
  python3 -m venv venv
  ./venv/bin/pip install -q -r requirements.txt
fi
PY=./venv/bin/python

echo
echo "==================== TestCase2 ===================="
$PY inspect_parts.py --folder data/AI_sample_CAD/TestCase2 --out output/TestCase2

echo
echo "========== Box: test photos vs CAD + reference BG_00.png =========="
$PY inspect_parts.py --folder data/AI_sample_CAD \
    --reference data/AI_sample_CAD/BG_00.png --out output/box

echo
echo "Done. Result images:"
ls output/TestCase2/*_result.png output/box/*_result.png
echo
echo "Web app:  ./venv/bin/streamlit run app.py   (opens in your browser)"
