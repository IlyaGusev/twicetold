#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
IDENTITY='gusev|keenable|phoenixilya|yallen|2611\.26286'
OUT=$PWD/data/work/arr
read -r DATASET DATASET_REVISION CODE_LINK < "$OUT/links.txt"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$OUT" "$STAGE/code" "$STAGE/data/data" "$STAGE/source"

printf '\\newcommand{\\CodeLink}{\\url{%s}}\n\\newcommand{\\DataLink}{\\url{%s}}\n' \
  "$CODE_LINK" "https://huggingface.co/datasets/$DATASET" > "$STAGE/source/links.tex"
(cd paper && TEXINPUTS="$STAGE/source:" nice -n 19 latexmk -pdf -bibtex -interaction=nonstopmode -outdir="$STAGE/build" arr.tex > "$OUT/build.log" 2>&1)

git ls-files -z -- . ':(exclude,glob)paper/*' ':!.github' ':!.gitattributes' ':!*.pdf' ':!CLAUDE.md' ':!scripts/arr.sh' ':!scripts/check_layout.py' |
  xargs -0 cp --parents -t "$STAGE/code"
cp -r data/gold data/README.md "$STAGE/data/data/"

cp -r paper/{acl.sty,acl_natbib.bst,refs.bib,prompts.tex,figs,tables} "$STAGE/source/"
cp "$STAGE/build/arr.bbl" "$STAGE/source/main.bbl"
awk '
  /\\ifdefined\\arr\\else.*\\fi$/ { next }
  /\\ifdefined\\arr$/ { sub(/\\ifdefined\\arr$/, ""); if ($0 != "") print; branch = "arr"; next }
  branch == "arr" && /^\\else$/ { branch = "arxiv"; next }
  branch != "" && /^\\fi/ { sub(/^\\fi */, ""); if ($0 != "") print; branch = ""; next }
  branch != "arxiv"
' paper/main.tex > "$STAGE/source/main.tex"
(cd "$STAGE/source" && nice -n 19 latexmk -pdf -bibtex -interaction=nonstopmode -outdir="$STAGE/source_build" main.tex >> "$OUT/build.log" 2>&1)
if ! cmp <(pdftotext -layout "$STAGE/build/arr.pdf" -) <(pdftotext -layout "$STAGE/source_build/main.pdf" -); then
  echo "the source archive does not give the submitted PDF; nothing packaged" >&2
  exit 1
fi

NOTE='Anonymous copy for review, without links to the paper. `scripts/post.sh` downloads an anonymous copy of the dataset,\
which leaves out `raw/`. To rerun only the council agreement check, unpack the data archive in this folder, then run\
`uv sync` and `scripts/post.sh --council-agreement`.'
sed -i -e "/^\[Paper (arXiv/,/^\[Citation/c\\$NOTE" \
  -e '/^## Build the paper/,/^## Checks/{/^## Checks/!d}' \
  -e '/^## Citation/,$d' "$STAGE/code/README.md"
sed -i '/HF_DATASET_REVISION: str/s/"[^"]*"/"'"$DATASET_REVISION"'"/' "$STAGE/code/src/settings.py"
grep -rlZE 'IlyaGusev|Ilya Gusev' "$STAGE/code" "$STAGE/data" | xargs -0 sed -i -e "/github\.com/!s#IlyaGusev/twicetold#$DATASET#g" -e 's/IlyaGusev/anonymous/g; s/Ilya Gusev/Anonymous/g'
grep -rlZ twicetold "$STAGE/code" | xargs -0 sed -i "s/twicetold/${DATASET##*/review-}/g"
sed -i '/^| `paper\/figs\/`/d' "$STAGE/code/README.md"

pdftotext "$STAGE/build/arr.pdf" "$STAGE/paper.txt"
pdfinfo "$STAGE/build/arr.pdf" > "$STAGE/paper_info.txt"
if grep -rniE "$IDENTITY" "$STAGE/paper.txt" "$STAGE/paper_info.txt" "$STAGE/code" "$STAGE/data"; then
  echo "identity found; nothing packaged" >&2
  exit 1
fi

rm -f "$OUT"/{paper.pdf,source.zip,code.zip,data.zip}
cp "$STAGE/build/arr.pdf" "$OUT/paper.pdf"
(cd "$STAGE/source" && zip -qrX "$OUT/source.zip" .)
(cd "$STAGE/code" && zip -qrX "$OUT/code.zip" .)
(cd "$STAGE/data" && zip -qrX "$OUT/data.zip" .)
ls -l "$OUT"
