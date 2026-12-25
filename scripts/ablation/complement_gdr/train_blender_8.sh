#!/usr/bin/env bash
set -euo pipefail

# Fixed blender/8-view setting; inherited N_VIEWS is overridden.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
N_VIEWS=8 exec bash "$script_dir/../_run.sh" complement_gdr blender "$@"
