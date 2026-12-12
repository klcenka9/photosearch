#!/usr/bin/env sh
# Run PhotoSearch from the source tree's virtual environment.
# No cd: relative folder arguments must mean the caller's directory.
exec "$(dirname "$0")/.venv/bin/python" -m photosearch "$@"
