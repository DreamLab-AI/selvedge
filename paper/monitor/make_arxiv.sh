#!/usr/bin/env bash
# Build the arXiv upload tree in monitor/arxiv/: flattened paths, TeX comments stripped from every
# .tex file, figures as PDF only, the .bbl beside the main file, and a check build with plain
# pdflatex + bibtex. Run after experiments/p3/make_paper_numbers.py and make_figures.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/arxiv"
rm -rf "$out"; mkdir -p "$out/figures"
strip() {  # drop unescaped % to end of line; drop lines that were only a comment
  python3 - "$1" "$2" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
out, join = [], False
for line in open(src, encoding="utf-8"):
    raw = line.rstrip("\n")
    m = re.search(r"(?<!\\)%", raw)
    if m and raw[:m.start()].strip() == "":
        continue                      # a whole-line comment
    s = raw[:m.start()] if m else raw.rstrip()
    if join:
        out[-1] += s.lstrip()         # the % joined this line to the previous one
    else:
        out.append(s)
    join = m is not None
text = re.sub(r"\n{3,}", "\n\n", "\n".join(out).strip("\n")) + "\n"
open(dst, "w", encoding="utf-8").write(text)
PY
}
strip "$here/paper.tex" "$out/paper.tex"
sed -i 's#\\bibliography{../refs,monitor}#\\bibliography{refs,monitor}#' "$out/paper.tex"
for f in p3-results p3-watchlists; do strip "$here/$f.tex" "$out/$f.tex"; done
cp "$here/../refs.bib" "$here/monitor.bib" "$out/"
cp "$here"/figures/fig-*.pdf "$out/figures/"
grep -n '%' "$out"/*.tex | grep -v '\\%' && { echo "comment left in arxiv tree" >&2; exit 1; } || true
grep -n -E '\.\./|/home/' "$out"/*.tex && { echo "non-local path in arxiv tree" >&2; exit 1; } || true
build=$(mktemp -d); cp -r "$out"/. "$build/"
( cd "$build" && pdflatex -interaction=nonstopmode paper.tex >/dev/null && bibtex paper >/dev/null \
  && pdflatex -interaction=nonstopmode paper.tex >/dev/null && pdflatex -interaction=nonstopmode paper.tex >/dev/null )
if grep -E "^!|Warning|Overfull|Underfull" "$build/paper.log"; then echo "warnings in arXiv build" >&2; exit 1; fi
grep -i warning "$build/paper.blg" | grep -v -- "-- 0" && { echo "bibtex warnings" >&2; exit 1; } || true
(cd "$here" && latexmk -pdf -interaction=nonstopmode paper.tex >/dev/null 2>&1)
[ "$(pdftotext "$here/paper.pdf" - | sha256sum)" = "$(pdftotext "$build/paper.pdf" - | sha256sum)" ] || { echo "arXiv build text differs from the working build" >&2; exit 1; }
cp "$build/paper.bbl" "$out/paper.bbl"
cp "$build/paper.bbl" "$here/paper.bbl"
echo "arxiv tree: $out ($(pdfinfo "$build/paper.pdf" | awk '/Pages/{print $2}') pages); build $build"
