#!/usr/bin/env sh
# Build dist/PhotoSearch/ from the virtual environment in .venv.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "No .venv found. Set it up first (see README, Setup)." >&2
    exit 1
fi
.venv/bin/python -m PyInstaller --noconfirm --clean photosearch.spec
echo "Built dist/PhotoSearch/ - start dist/PhotoSearch/PhotoSearch"
