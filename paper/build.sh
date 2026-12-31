#!/bin/bash
# Reproducible build (pdflatex + bibtex via latexmk).
cd "$(dirname "$0")"
[ -n "$TEXBIN" ] && export PATH="$TEXBIN:$PATH"   # optional: directory of the TeX binaries
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1798761600} FORCE_SOURCE_DATE=1 TZ=UTC
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex > build.log 2>&1; rc=$?
cp -f build/main.pdf main.pdf 2>/dev/null
grep -E "^! |Warning: (Reference|Citation)|Overfull \\\\hbox \([0-9]{2,}" build/main.log | sort | uniq -c | sort -rn | head -40
echo "rc=$rc"
