#!/bin/bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PARTITION="${PARTITION:-emergency_acd}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/outputs/base_hyp_matrix_sports_v1}"
HISTORY_DIR="${HISTORY_DIR:-${REPO_DIR}/history}"
SEMANTIC_EMBEDDING_MODEL="${SEMANTIC_EMBEDDING_MODEL:-${REPO_DIR}/models/google/flan-t5-xl}"

cd "${REPO_DIR}" || exit 1
mkdir -p "${HISTORY_DIR}"

semantic_stdout="${HISTORY_DIR}/output_semantic_sports_seed42_v1.txt"
semantic_stderr="${HISTORY_DIR}/error_semantic_sports_seed42_v1.txt"

semantic_job_id="$(
  sbatch \
    -p "${PARTITION}" \
    -J "s42_v1_sem" \
    -o "${semantic_stdout}" \
    -e "${semantic_stderr}" \
    --export=ALL,OUTPUT_ROOT="${OUTPUT_ROOT}",MATRIX_RUNS="sports:42",SEMANTIC_EMBEDDING_MODEL="${SEMANTIC_EMBEDDING_MODEL}" \
    my_job_base_hyp_matrix.sh | awk '{print $4}'
)"

echo "semantic_job_id=${semantic_job_id}"

launcher_stdout="${HISTORY_DIR}/output_submit_downstream_sports_seed42_v1.txt"
launcher_stderr="${HISTORY_DIR}/error_submit_downstream_sports_seed42_v1.txt"

sbatch \
  -d "afterok:${semantic_job_id}" \
  -p acd_u \
  --gres=gpu:1 \
  --ntasks-per-node=1 \
  --cpus-per-task=4 \
  -J "s42_v1_submit" \
  -o "${launcher_stdout}" \
  -e "${launcher_stderr}" \
  --wrap="cd ${REPO_DIR} && RUN_ROOT=${OUTPUT_ROOT}/sports_seed42 PARTITION=acd_u bash scripts/submit_sports_seed42_candidate_downstreams.sh"
