# Initial database contains all mateches from 2008 to 2026. This script
# moves the matches corresponding to the post impact player rule into
# the recents subdir

#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

files=(*.json)
if (( ${#files[@]} == 0 )); then
  echo "No JSON files found."
  exit 0
fi

mkdir -p recents

python3 - "${files[@]}" <<'PY'
import json
import os
import shutil
import sys

dest_dir = "recents"

for path in sys.argv[1:]:
    print(f"processing {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dates = data.get("info", {}).get("dates", [])
    if not dates:
        continue

    year_str = str(dates[0])[:4]
    if year_str.isdigit() and int(year_str) >= 2023:
        shutil.move(path, os.path.join(dest_dir, os.path.basename(path)))
PY
