#!/bin/bash
# Download the reference papers and extract their text (compute node only).
set -u
cd /coc/flash10/ksingara3/diffusion-psych/papers
for id in 2603.29895 2609.13047 2605.07078; do
  [ -s "$id.pdf" ] || curl -sL -A "Mozilla/5.0 (research client)" -o "$id.pdf" "https://arxiv.org/pdf/$id"
done
PY=/coc/flash10/ksingara3/miniconda3/bin/python
for f in *.pdf; do
  $PY -I -c "
import sys, pypdf
r = pypdf.PdfReader(sys.argv[1])
open(sys.argv[2], 'w', encoding='utf-8').write('\n\n=== PAGE ===\n'.join((p.extract_text() or '') for p in r.pages))
" "$f" "${f%.pdf}.txt" || echo "FAILED $f"
done
ls -la
