#!/usr/bin/env bash
set -euo pipefail

# Fixed mipnerf360/12-view setting; inherited N_VIEWS is overridden.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
N_VIEWS=12 exec bash "$script_dir/../_run.sh" complement_gdr mipnerf360 "$@"
