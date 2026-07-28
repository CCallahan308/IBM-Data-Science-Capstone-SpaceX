#!/usr/bin/env bash
# Full pipeline: raw data -> figures -> PDF. Safe to re-run.
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

for stage in \
    01_data_collection_api \
    02_webscraping \
    03_data_wrangling \
    04_eda_visualization \
    05_eda_sql \
    06_folium_map \
    08_predictive_modeling
do
    echo "=== $stage ==="
    python "src/${stage}.py"
done

echo "=== 07_dash_app (figure export) ==="
python src/07_dash_app.py --export

echo "=== build_report ==="
python build_report.py

echo
echo "Done. Serve the dashboard with: python src/07_dash_app.py"
