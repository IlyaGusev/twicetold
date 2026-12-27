#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
IDENTITY='gusev|keenable|phoenixilya|yallen|2611\.26286'
OUT=$PWD/data/work/arr
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$OUT" "$STAGE/code" "$STAGE/data/data"

(cd paper && nice -n 19 latexmk -pdf -bibtex -interaction=nonstopmode -outdir="$STAGE/build" arr.tex > "$OUT/build.log" 2>&1)

git ls-files -z -- . ':(exclude,glob)paper/*' ':!.github' ':!CLAUDE.md' ':!scripts/arr.sh' ':!scripts/check_layout.py' |
  xargs -0 cp --parents -t "$STAGE/code"
cp -r data/gold data/README.md "$STAGE/data/data/"

NOTE='Anonymous copy for review, without links to the paper and the full dataset. `release.py pull` and the full\
`post.sh` run need that dataset and do not work here. To rerun the council agreement check, unpack the data archive in\
this folder, then run `uv sync` and `scripts/post.sh --council-agreement`.'
sed -i -e "/^\[Paper (arXiv/,/^\[Citation/c\\$NOTE" \
  -e '/^## Build the paper/,/^## Checks/{/^## Checks/!d}' \
  -e '/^## Citation/,$d' "$STAGE/code/README.md"
sed -i '/HF_DATASET_REVISION: str/s/"[^"]*"/"anonymous"/' "$STAGE/code/src/settings.py"
grep -rlZE 'IlyaGusev|Ilya Gusev' "$STAGE/code" "$STAGE/data" | xargs -0 sed -i 's/IlyaGusev/anonymous/g; s/Ilya Gusev/Anonymous/g'

pdftotext "$STAGE/build/arr.pdf" "$STAGE/paper.txt"
pdfinfo "$STAGE/build/arr.pdf" > "$STAGE/paper_info.txt"
if grep -rniE "$IDENTITY" "$STAGE/paper.txt" "$STAGE/paper_info.txt" "$STAGE/code" "$STAGE/data"; then
  echo "identity found; nothing packaged" >&2
  exit 1
fi

rm -f "$OUT"/{paper.pdf,code.zip,data.zip}
cp "$STAGE/build/arr.pdf" "$OUT/paper.pdf"
(cd "$STAGE/code" && zip -qrX "$OUT/code.zip" .)
(cd "$STAGE/data" && zip -qrX "$OUT/data.zip" .)
ls -l "$OUT"
