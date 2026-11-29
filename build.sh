#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ -n "${LATEX_ENGINE:-}" ]]; then
  command -v latexmk >/dev/null || { echo "latexmk is required for LATEX_ENGINE=$LATEX_ENGINE" >&2; exit 127; }
  case "$LATEX_ENGINE" in
    pdflatex) latexmk -pdf -interaction=nonstopmode -file-line-error main.tex ;;
    xelatex) latexmk -xelatex -interaction=nonstopmode -file-line-error main.tex ;;
    *) echo "LATEX_ENGINE must be pdflatex or xelatex" >&2; exit 2 ;;
  esac
elif command -v tectonic >/dev/null; then
  tectonic -Z search-path=font_support --keep-logs main.tex
elif command -v latexmk >/dev/null; then
  latexmk -pdf -interaction=nonstopmode -file-line-error main.tex
else
  echo "Install Tectonic or latexmk with a LaTeX engine to build this paper." >&2
  exit 127
fi
