#!/usr/bin/env bash
set -euo pipefail

# Original DropGaussian.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
n_views=${N_VIEWS:-8}
iterations=${ITERATIONS:-10000}
resolution=${RESOLUTION:-1}
output_root=${OUTPUT_ROOT:-$repo_root/output/mvs_only/dropgaussian/blender${n_views}}

MODE=dropgaussian DATASET=blender \
N_VIEWS="$n_views" ITERATIONS="$iterations" RESOLUTION="$resolution" \
OUTPUT_ROOT="$output_root" \
exec bash "$repo_root/scripts/all/train_mvsdrop_benchmark.sh" "$@"
