#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project_root="$(pwd)"
shared_root="${STEER_RAE_ROOT:-${VL_SHARED_ROOT:-$project_root}}"
python_bin="${PYTHON_BIN:-python}"
export STEER_RAE_ROOT="$shared_root"
config="${1:?Usage: launch_steer_v2_stage2.sh configs/steer_rae_v2_stage2_anchored.yaml [trainer options]}"
shift
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-4}" \
  -m steer_rae_v2.train_stage2_edit --config "$config" "$@"
