#!/usr/bin/env bash
# Run the full LOSO experiment battery for the REFED project.
# Each experiment is skipped if its summary.json already exists.
# Failures are logged but do not stop the remaining experiments.

VENV=/Users/pangjieyao/Desktop/Scientific-agent-skills/.venv-research/bin/activate
DATA_DIR=/Users/pangjieyao/Desktop/Scientific-agent-skills/research-project/data/processed/refed_features_v1
EXP_ROOT=/Users/pangjieyao/Desktop/Scientific-agent-skills/research-project/experiments
EPOCHS=100
PATIENCE=15
BATCH_SIZE=512

cd /Users/pangjieyao/Desktop/Scientific-agent-skills/research-project || exit 1
source "${VENV}"

prefix_for_task() {
    case "$1" in
        classification) echo "cls" ;;
        regression) echo "reg" ;;
        *) echo "$1" ;;
    esac
}

run_exp() {
    local task=$1
    local model=$2
    local prefix=$(prefix_for_task "${task}")
    local out_dir="${EXP_ROOT}/${prefix}_${model}"
    local dropout_arg=""
    if [ "${model}" = "robust_fusion" ]; then
        dropout_arg="--modality-dropout 0.2"
    fi

    if [ -f "${out_dir}/summary.json" ]; then
        echo "[SKIP] ${task}/${model}: summary.json already exists."
        return 0
    fi

    echo "===== ${task}: ${model} ====="
    python3 src/models/evaluate.py \
        --data-dir "${DATA_DIR}" \
        --output-dir "${out_dir}" \
        --model "${model}" \
        --task "${task}" \
        ${dropout_arg} \
        --epochs "${EPOCHS}" \
        --patience "${PATIENCE}" \
        --batch-size "${BATCH_SIZE}"
    local exit_code=$?
    if [ ${exit_code} -ne 0 ]; then
        echo "[FAIL] ${task}/${model} exited with code ${exit_code}. Continuing..."
    else
        echo "[DONE] ${task}/${model}"
    fi
    return ${exit_code}
}

# Classification experiments
run_exp classification eeg
run_exp classification fnirs
run_exp classification early_fusion
run_exp classification robust_fusion

# Regression experiments
run_exp regression eeg
run_exp regression fnirs
run_exp regression early_fusion
run_exp regression robust_fusion

echo "Experiment battery finished."
