#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/cppp"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

"$BIN" hello --threads 2 > "$TMP/hello.txt"
"$BIN" lab1 --sizes 32 --threads 2 --repeats 1 --out "$TMP/lab1.csv"
"$BIN" lab2-pi --sizes 10000 --threads 2 --repeats 1 --out "$TMP/pi.csv"
"$BIN" lab2-mat --shapes 128x128x128 --threads 2 --repeats 1 --out "$TMP/matrix.csv"
"$BIN" lab3-sort --sizes 128 --threads 2 --repeats 1 --bubble-max 128 --out "$TMP/sort.csv"
"$BIN" make-image --path "$TMP/input.bmp" --width 32 --height 24 --seed 3
"$BIN" lab3-image --input "$TMP/input.bmp" --ksizes 3 --threads 2 --repeats 1 --output-dir "$TMP/lab3" --out "$TMP/lab3.csv"
"$BIN" lab4 --input "$TMP/input.bmp" --ksizes 3 --threads 2 --repeats 1 --output-dir "$TMP/lab4" --out "$TMP/lab4.csv"

python3 - "$TMP" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in ('lab1.csv', 'pi.csv', 'matrix.csv', 'sort.csv', 'lab3.csv', 'lab4.csv'):
    with (root / name).open(newline='') as stream:
        rows = list(csv.reader(stream))
    assert len(rows) > 1, f'{name}: no measurements'
    assert all(len(row) == len(rows[0]) for row in rows), f'{name}: malformed CSV rows'
assert 'Hello World!' in (root / 'hello.txt').read_text()
print('Smoke tests passed: OpenMP tasks, matrix/sort correctness, BMP filters, CSV output.')
PY
