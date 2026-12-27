#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
export CONFIG="${CONFIG:-configs/train_paired_proxy_drift.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,4,5,6,7}"
exec bash "$project_root/scripts/train_first_frame_drift.sh" "$@"
