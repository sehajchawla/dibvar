#!/bin/bash
# Build the paper PDF: bash paper/build.sh (from repo root or paper/)
cd "$(dirname "$0")" && pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex > build.txt
grep -E "^!|undefined|Overfull" build.txt; echo "pages: $(pdfinfo main.pdf | awk '/Pages/{print $2}')"
