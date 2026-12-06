#!/bin/bash
# Runs every experiment in order; safe to re-run, finished questions are skipped.
cd "$(dirname "$0")"; set -e
export PYTHONUTF8=1 HF_HUB_OFFLINE=1
# Windows venvs keep python in Scripts/, Linux and Colab in bin/; PY=python also works
if [ -z "$PY" ]; then if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python; elif [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi; fi
for s in test held; do for m in dense bm25 hybrid; do $PY improved/rag.py retrieve --set $s --mode $m; done; done
$PY baseline/evaluate.py --n 100
$PY improved/rag.py generate --set test --mode dense  --prompt simple --run B_dense_instruct
$PY improved/rag.py generate --set test --mode hybrid --prompt simple --run C_hybrid_simple
$PY improved/rag.py generate --set test --mode hybrid --prompt legal  --run D_hybrid_legal
$PY improved/rag.py generate --set test --mode hybrid --prompt legal  --run F_hybrid_legal_512 --max_new 512
$PY improved/rag.py generate --set test --prompt closed --run E_closed_book
$PY baseline/evaluate.py --held
$PY improved/rag.py generate --set held --mode hybrid --prompt legal --run F_hybrid_legal_512 --max_new 512
$PY improved/score.py
$PY improved/bootstrap.py
