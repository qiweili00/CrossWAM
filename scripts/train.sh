#!/usr/bin/env bash
# Training launcher (accelerate + DeepSpeed ZeRO-1). Run from the repository root.
#
# Usage:
#   bash scripts/train.sh <task> [hydra_overrides...]
#
#   bash scripts/train.sh crosswam_wam                       # world-action model
#   bash scripts/train.sh crosswam_refiner                   # two-frame refiner
#   bash scripts/train.sh crosswam_wam paths.dataset=/data/robotwin2.0_crosswam wandb.enabled=true
#
# Outputs go to ./runs/<task>/<run_id><RUN_SUFFIX>/ (config, checkpoints, eval videos).
#
# Environment variables:
#   RESOURCE_GPU                 GPUs (processes) per node (default 1)
#   WORLD_SIZE / RANK            number of nodes / rank of this node (default 1 / 0)
#   MASTER_ADDR / MASTER_PORT    address/port of node 0 (default 127.0.0.1 / 29500)
#   RUN_ID                       run directory name (default: node 0's start time, shared with all nodes)
# On multi-node clusters the four node variables are used here to agree on one run directory; the
# torch.distributed rendezvous of the per-node processes comes from the cluster launcher's
# environment (torchrun PET_* variables).
#   RUN_SUFFIX                   appended to the run directory and wandb run name (e.g. "_repro")
#   WANDB_PROJECT                wandb project (default crosswam); set WANDB_API_KEY and pass
#                                wandb.enabled=true to log
set -euo pipefail

export WANDB_PROJECT="${WANDB_PROJECT:-crosswam}"

TASK_BASENAME="${1:?Usage: bash scripts/train.sh <task> [hydra_overrides...]}"
shift
EXTRA_ARGS=("$@")
TASK_BASENAME="${TASK_BASENAME%.yaml}"
RUN_SUFFIX="${RUN_SUFFIX:-}"

NPROC_PER_NODE="${RESOURCE_GPU:-1}"
# RESOURCE_GPU may be set as a float (e.g. "1.00"); coerce to an integer.
NPROC_PER_NODE="${NPROC_PER_NODE%.*}"
NUM_MACHINES="${WORLD_SIZE:-1}"
MACHINE_RANK="${RANK:-0}"
MAIN_PROCESS_IP="${MASTER_ADDR:-127.0.0.1}"
MAIN_PROCESS_PORT="${MASTER_PORT:-29500}"

if [[ -z "${RUN_ID:-}" ]]; then
  if (( NUM_MACHINES <= 1 )); then
    RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
  else
    RUN_ID_SYNC_TIMEOUT="${RUN_ID_SYNC_TIMEOUT:-180}"
    RUN_ID_SYNC_PORT="${RUN_ID_SYNC_PORT:-$((MAIN_PROCESS_PORT + 11))}"

    export RUN_ID_SYNC_HOST="${MAIN_PROCESS_IP}"
    export RUN_ID_SYNC_PORT
    export RUN_ID_SYNC_TIMEOUT
    export RUN_ID_SYNC_MACHINE_RANK="${MACHINE_RANK}"
    export RUN_ID_SYNC_NUM_MACHINES="${NUM_MACHINES}"
    export RUN_ID_SYNC_TASK_BASENAME="${TASK_BASENAME}"

    # All machines agree on rank 0's timestamp (via a torch TCPStore) so they share one output_dir.
    RUN_ID="$(
      python - <<'PY'
import datetime
import os
from datetime import timedelta

import torch.distributed as dist

host = os.environ["RUN_ID_SYNC_HOST"]
port = int(os.environ["RUN_ID_SYNC_PORT"])
timeout_s = int(os.environ["RUN_ID_SYNC_TIMEOUT"])
machine_rank = int(os.environ["RUN_ID_SYNC_MACHINE_RANK"])
num_machines = int(os.environ["RUN_ID_SYNC_NUM_MACHINES"])
task_basename = os.environ.get("RUN_ID_SYNC_TASK_BASENAME", "train")

store = dist.TCPStore(
    host_name=host,
    port=port,
    world_size=num_machines,
    is_master=(machine_rank == 0),
    timeout=timedelta(seconds=timeout_s),
)
key = f"run_id::{task_basename}"
if machine_rank == 0:
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    store.set(key, run_id)
run_id = store.get(key).decode("utf-8")
print(run_id)
PY
    )"

    echo "[run_id_sync] mode=tcpstore host=${RUN_ID_SYNC_HOST} port=${RUN_ID_SYNC_PORT} timeout_s=${RUN_ID_SYNC_TIMEOUT} run_id=${RUN_ID}"
  fi
fi

echo "[launch] task=${TASK_BASENAME} nproc_per_node=${NPROC_PER_NODE} num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} run_id=${RUN_ID}"

accelerate launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes "${NPROC_PER_NODE}" \
  scripts/train.py \
  "output_dir=./runs/${TASK_BASENAME}/${RUN_ID}${RUN_SUFFIX}" \
  "wandb.name=${TASK_BASENAME}${RUN_SUFFIX}" \
  "task=${TASK_BASENAME}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
