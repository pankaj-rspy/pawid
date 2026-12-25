#!/usr/bin/env bash
# Run one module with a hard memory cap. If it overshoots, this whole job stops
# (workers included) and the rest of the computer is left alone.
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>/tmp/pawid.lock
flock -n 9 || { echo "Another PawID job is running." >&2; exit 1; }
# Small jobs can ask for less, e.g. PAWID_MEM=1200.
PYTHON=$(command -v python3); [[ -f local.mk ]] && . ./local.mk
mem=${PAWID_MEM:-2500}; need=$((mem + 500))
free_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
(( free_mb >= need )) || { echo "Only ${free_mb} MB of memory free; need ${need}. Close some apps first." >&2; exit 1; }
systemd-run --user --pipe --wait --collect -q --same-dir \
  -p MemoryMax=${mem}M -p MemorySwapMax=256M -p OOMPolicy=kill -p Nice=10 -p RuntimeMaxSec=3600 \
  -E PYTHONPATH=src "$PYTHON" -W ignore -m "$@"
