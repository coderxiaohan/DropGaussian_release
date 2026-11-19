#!/usr/bin/env bash
set -euo pipefail

# Existing Blender policy: random initialization, native ADC, protected DPP.
# No MVS or EGD densification gate; equivalent to dpp_only with matched settings.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/../_run.sh" complement_dpp blender "$@"
