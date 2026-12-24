#!/bin/sh
# Execute notebooks in place: sh tools/run_notebooks.sh 10 12
cd "$(dirname "$0")/../notebooks" || exit 1
for n in "$@"; do for f in "$n"_*.ipynb; do
  echo "== $f"; nice -n 15 python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$f" 2>&1 | grep -vE "^\[NbConvertApp\] (Converting|Writing)" | tail -8
done; done
