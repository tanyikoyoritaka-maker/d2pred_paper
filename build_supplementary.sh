#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tectonic -Z search-path=font_support --keep-logs supplementary_sensitivity.tex
