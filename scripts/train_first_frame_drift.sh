#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
export CONFIG="${CONFIG:-configs/train_first_frame_drift.json}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-6}"
mode="${1:-train}"
if (( $# > 0 )); then shift; fi
exec bash "$project_root/scripts/train_maskdists.sh" "$mode" stage1 "$@"
