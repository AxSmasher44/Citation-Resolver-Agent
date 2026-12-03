#!/usr/bin/env bash
# One-time setup: find Python 3.11+, create .venv, install pinned packages, run the offline tests.
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for cand in python3.13 python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 or newer is required (python3 --version shows what you have)." >&2
  exit 1
fi
echo "Using $("$PY" --version) ($(command -v "$PY"))"

if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
echo "Installed packages. Running the offline tests (no network, no API key needed)..."
.venv/bin/python -m pytest -q -p no:cacheprovider
chmod +x resolve
echo
echo "Ready. Next:  ./resolve \"<a citation>\"   (the first run asks for the API key once)"
