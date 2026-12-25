#!/usr/bin/env bash
set -euo pipefail

# Fixed llff/3-view setting; inherited N_VIEWS is overridden.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
N_VIEWS=3 exec bash "$script_dir/../_run.sh" complement_gdr llff "$@"
