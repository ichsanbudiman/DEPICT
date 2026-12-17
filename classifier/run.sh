#!/bin/bash

#SBATCH --time=02-00:00:00
#SBATCH --gpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --nodes=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --job-name=6cls_best

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

export ENABLE_TF32="${ENABLE_TF32:-1}"
export CUDNN_BENCHMARK="${CUDNN_BENCHMARK:-1}"
export DETERMINISTIC_CUDNN="${DETERMINISTIC_CUDNN:-0}"
export DATA_NUM_WORKERS="${DATA_NUM_WORKERS:-8}"
export DATA_PREFETCH_FACTOR="${DATA_PREFETCH_FACTOR:-2}"
export SUBGRAPH_FOLDER="${SUBGRAPH_FOLDER:-subgraph_pruned}"

export EDGE_FEATURES=0
export ZERO_NODE=0
export DROP_USES_CREATES=0
export ZERO_CREATES=0
export ZERO_USES=0
export CLASS_WEIGHTED=1

_project="$(cd .. && pwd)"
export SPLITS_DIR="${_project}/folds/lpo_10fold"
if [[ -z "${DATASET_PATH:-}" && -d "${_project}/dpd_graph_dataset_creator/dpd_graph_v5/dataset" ]]; then
  export DATASET_PATH="${_project}/dpd_graph_dataset_creator/dpd_graph_v5/dataset"
fi
unset _project

if [[ -z "${DATASET_PATH:-}" ]]; then
  echo "Set DATASET_PATH to the graph tree." >&2
  exit 1
fi
if [[ ! -d "${SPLITS_DIR}" ]]; then
  echo "Fold directory not found: ${SPLITS_DIR}" >&2
  exit 1
fi

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
export GNN_LOGS_DIR="${GNN_LOGS_DIR:-logs/R-6CLS-V5-LPO10-NOEDGE_${STAMP}}"
mkdir -p logs

echo "[job] reported detector"
echo "  DATASET_PATH=${DATASET_PATH}"
echo "  SPLITS_DIR=${SPLITS_DIR}"
echo "  EDGE_FEATURES=${EDGE_FEATURES}"
echo "  CLASS_WEIGHTED=${CLASS_WEIGHTED}"
echo "  GNN_LOGS_DIR=${GNN_LOGS_DIR}"

exec python3 -u run.py
