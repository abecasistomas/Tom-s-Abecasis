#!/bin/bash
# Double-click this file to open the app on a Mac.
# The first run installs Python 3.12 and the packages into .venv (2-3 minutes, no password needed).
cd "$(dirname "$0")" || exit 1
echo "Risk-Managed Momentum app"
fail() { echo; echo "$1"; read -r -p "Press Enter to close this window."; exit 1; }
if [ ! -x ".venv/bin/streamlit" ]; then
  echo "First run: installing Python 3.12 and the packages (2-3 minutes)..."
  UV="$(command -v uv)"
  if [ -z "$UV" ]; then
    /usr/bin/python3 -m pip install --user --quiet --disable-pip-version-check uv || fail "Could not install uv."
    UV="$(/usr/bin/python3 -m site --user-base)/bin/uv"
  fi
  "$UV" venv --python 3.12 .venv || fail "Could not install Python 3.12."
  "$UV" pip install --python .venv/bin/python -r requirements.txt || fail "Could not install the packages."
fi
export SSL_CERT_FILE="$(.venv/bin/python -m certifi)"
echo
echo "Opening the app in your browser (the first load downloads the data, about a minute)."
echo "Keep this window open. To stop the app, press Ctrl+C here or close the window."
( sleep 5; open "http://localhost:8501" ) &
.venv/bin/streamlit run app.py --server.port 8501
