#!/usr/bin/env bash
# Makes a PDF of one section, with its figures. Needs pandoc and xelatex.
#   paper/build.sh 3-caspr
set -euo pipefail
cd "$(dirname "$0")"
name="${1:?name of the section, such as 3-caspr}"
mkdir -p out
sed -e 's#(figures/\(.*\)\.png)#(figures/\1.pdf)#' "$name.md" > "out/$name.tmp.md"
pandoc "out/$name.tmp.md" -o "out/$name.pdf" --pdf-engine=xelatex -H header.tex --resource-path=. \
  -V geometry:a4paper,margin=2.5cm -V fontsize=11pt -V linestretch=1.15 \
  -V mainfont="TeX Gyre Termes" -V monofont="Latin Modern Mono"
rm "out/$name.tmp.md"
echo "paper/out/$name.pdf"
