#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
  else
    python3 -m venv .venv
  fi
fi
dashboard_requirements=( -r requirements-frontend.txt )
if [[ "${1:-}" == "--with-extras" ]]; then
  dashboard_requirements+=( -r requirements-frontend-extras.txt )
  shift
fi
if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python "${dashboard_requirements[@]}"
else
  .venv/bin/python -m pip install "${dashboard_requirements[@]}"
fi
exec .venv/bin/python -m streamlit run app.py "$@"
