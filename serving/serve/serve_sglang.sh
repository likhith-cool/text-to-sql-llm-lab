#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
exec "${LAB_PYTHON:-python}" -m llm_lab.engines serve --engine sglang "$@"
