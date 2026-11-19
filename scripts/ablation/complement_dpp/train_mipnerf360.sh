#!/usr/bin/env bash
set -euo pipefail

# Coverage initialization + native ADC + protected DPP; no EGD densification gate.
# N_VIEWS / GPU_ID select the setting; --dry-run previews without training.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/../_run.sh" complement_dpp mipnerf360 "$@"
