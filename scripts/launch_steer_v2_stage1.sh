#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
shared_root="${SHARED_ROOT:-$project_root}"
python_bin="${STAGE1_PYTHON:-python}"
config="${CONFIG:-configs/steer_rae_v2_stage1_anchored.yaml}"
data_config="${DATA_CONFIG:-configs/data_local.yaml}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
nproc="${NPROC:-${#devices[@]}}"
if [[ "$nproc" == 0 ]]; then
    nproc=1
fi

export HF_HOME="${HF_HOME:-$shared_root/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export PYTHONPATH="$project_root/SteerViT/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$project_root"
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="$nproc" \
    -m steer_rae_v2.train_stage1_qwen_steer --config "$config" --data-config "$data_config" \
    --shared-root "$shared_root" "$@"
