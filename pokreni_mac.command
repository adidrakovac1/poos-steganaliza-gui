#!/bin/bash
# Dvoklik pokreće aplikaciju. Prvi put pravi okruženje i instalira biblioteke.
cd "$(dirname "$0")" || exit 1
OKR="$HOME/.poos_gui_okruzenje"
if ! cmp -s requirements.txt "$OKR/instalirano.txt"; then
  PY=""
  for p in python3.12 python3.13 python3.11; do command -v $p >/dev/null && PY=$p && break; done
  echo "Instaliram biblioteke, traje nekoliko minuta. Aplikacija se poslije otvara sama."
  if [ -x "$OKR/bin/python" ]; then :
  elif command -v uv >/dev/null; then uv venv --python 3.12 "$OKR" --seed
  elif [ -n "$PY" ]; then $PY -m venv "$OKR"
  else echo "Potreban je Python 3.11, 3.12 ili 3.13 (python.org)."; read -r; exit 1; fi
  "$OKR/bin/python" -m pip install -r requirements.txt && cp requirements.txt "$OKR/instalirano.txt" || { echo "Instalacija nije uspjela."; read -r; exit 1; }
fi
exec "$OKR/bin/python" desktop.py
