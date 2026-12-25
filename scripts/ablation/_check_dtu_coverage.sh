#!/usr/bin/env bash
set -euo pipefail

# Read-only resource preflight for complementary-initialization entry points.
# Reuse the exact training split and MVS resolver; inspect selected NPZ headers.
n_views=${1:?A DTU training-view count is required}
shift
if [[ ${DRY_RUN:-0} == 1 ]]; then
    exit 0
fi
for argument in "$@"; do
    case "$argument" in --dry-run|-h|--help) exit 0 ;; esac
done
if ! [[ "$n_views" =~ ^[1-9][0-9]*$ ]]; then
    echo 'DTU preflight requires a positive training-view count.' >&2
    exit 2
fi
data_root=${DATA_ROOT:-/home/wuxiaohan/wxh/data/DTU_colmap}
read -r -a scenes <<< "${SCENES:-scan8 scan21 scan30 scan31 scan34 scan38 scan40 scan41 scan45 scan55 scan63 scan82 scan103 scan110 scan114}"
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "${PYTHON_BIN:-python}" "$script_dir/_check_dtu_coverage.py" \
    --data-root "$data_root" --n-views "$n_views" --scenes "${scenes[@]}" \
    --mvs-init-path "${MVS_INIT_PATH:-}"
