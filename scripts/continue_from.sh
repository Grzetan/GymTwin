#!/usr/bin/env bash
# Kontynuacja treningu z modelu w repo: scripts/continue_from.sh 10 runs/dalej [dodatkowe opcje train.py]
set -euo pipefail
cd "$(dirname "$0")/.."
kg="$1"; out="$2"; shift 2
[ -e "$out/last.zip" ] && { echo "$out już istnieje, użyj: train.py --resume $out"; exit 1; }
mkdir -p "$out"
cp "models/chinup_nadchwyt/best_${kg}kg.zip" "$out/last.zip"
cp "models/chinup_nadchwyt/best_${kg}kg_norm.pkl" "$out/last_norm.pkl"
echo "$kg" > "$out/knee_kg.txt"
exec .venv/bin/python scripts/train.py --resume "$out" "$@"
