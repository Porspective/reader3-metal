#!/bin/sh
# A private, standalone environment for the quick check only.
set -eu
cd "$(dirname "$0")"
base=${PYTHON:-python3.12}
venv=.reader3-quickcheck
if [ ! -e "$venv" ]; then
  "$base" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
  "$base" -m venv "$venv"
elif [ ! -f "$venv/pyvenv.cfg" ] || [ -L "$venv" ]; then
  echo "Expected a local venv at $venv" >&2
  exit 1
fi
py="$venv/bin/python"
"$py" -m pip install --disable-pip-version-check -r requirements.txt
exec "$py" quickcheck.py "$@"
