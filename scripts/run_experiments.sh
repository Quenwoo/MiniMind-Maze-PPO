#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
maze_python="${PYTHON_BIN:-.venv/bin/python}"
maze_config="${1:-configs/default.json}"
maze_output="${2:-runs/experiment_$(date +%Y%m%d_%H%M%S)}"
"$maze_python" -m maze_rl --config "$maze_config" prepare
"$maze_python" -u -m maze_rl --config "$maze_config" experiments --output "$maze_output"
