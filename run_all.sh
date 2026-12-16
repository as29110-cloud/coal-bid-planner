#!/bin/bash
# Rebuild everything after new ECL result PDFs are added.
# 1) put new PDFs in pdf/ named ECL_YYYY-MM-DD_PLATFORM_i.pdf  2) run: bash run_all.sh
set -e; D=$(cd "$(dirname "$0")" && pwd)
for f in "$D"/pdf/*.pdf; do t="$D/txt/$(basename "${f%.pdf}").txt"; [ -f "$t" ] || pdftotext -layout "$f" "$t"; done
python3 "$D/parse2.py" "$D/txt" "$D/bids.csv"
python3 "$D/model3.py" "$D"     # walk-forward back-test
python3 "$D/final.py" "$D"      # win chances + current prices -> predictions.json
python3 "$D/build_page.py" "$D" # -> coal_bid_planner.html
cp "$D/coal_bid_planner.html" "$D/index.html"   # page served at the free web link
