#!/usr/bin/env bash
set -Eeuo pipefail

log() {
    printf '[gpuai-bootstrap] %s\n' "$*" >&2
}

on_error() {
    status=$?
    log "ERROR at line $BASH_LINENO, exit code $status"
    log "repo_dir=$repo_dir dataset_dir=$dataset_dir"
    exit "$status"
}
trap on_error ERR

SECONDS=0

repo_dir=$(printenv BOOTSTRAP_REPO_DIR || true)
if [ -z "$repo_dir" ]; then repo_dir=$PWD; fi

dataset_url=$(printenv UAV_DATASET_URL || true)
if [ -z "$dataset_url" ]; then
    dataset_url=https://github.com/saraalemadi/DroneAudioDataset.git
fi
dataset_ref=$(printenv UAV_DATASET_REF || true)
dataset_name=$(printenv UAV_DATASET_NAME || true)
if [ -z "$dataset_name" ]; then dataset_name=DroneAudioDataset; fi
dataset_dir=$(printenv UAV_DATASET_DIR || true)
if [ -z "$dataset_dir" ]; then dataset_dir=$repo_dir/data/$dataset_name; fi
git_token=$(printenv GIT_TOKEN || true)
dataset_ref_log=$dataset_ref
if [ -z "$dataset_ref_log" ]; then dataset_ref_log=default; fi

log "Repository: $repo_dir"
log "Dataset URL: $(printf '%s' "$dataset_url" | sed -E 's#(https?://)[^/@]+:[^/@]+@#\1***:***#')"
log "Dataset ref: $dataset_ref_log"
log "Dataset directory: $dataset_dir"
log "git_token_present=$([ -n "$git_token" ] && printf yes || printf no)"

rm -rf "$dataset_dir"
mkdir -p "$(dirname "$dataset_dir")"

if [ -n "$git_token" ]; then
    askpass=$(mktemp)
    chmod 0700 "$askpass"
    trap 'rm -f "$askpass"' RETURN
    cat >"$askpass" <<'ASKPASS'
#!/usr/bin/env sh
case "$1" in
    *[Uu]sername*) printf '%s\n' x-access-token ;;
    *) printf '%s\n' "$GIT_TOKEN" ;;
esac
ASKPASS
    if [ -n "$dataset_ref" ]; then
        GIT_ASKPASS="$askpass" GIT_TERMINAL_PROMPT=0 \
            git -c credential.helper= clone --depth 1 --branch "$dataset_ref" \
            "$dataset_url" "$dataset_dir"
    else
        GIT_ASKPASS="$askpass" GIT_TERMINAL_PROMPT=0 \
            git -c credential.helper= clone --depth 1 "$dataset_url" "$dataset_dir"
    fi
elif [ -n "$dataset_ref" ]; then
    GIT_TERMINAL_PROMPT=0 git clone --depth 1 --branch "$dataset_ref" \
        "$dataset_url" "$dataset_dir"
else
    GIT_TERMINAL_PROMPT=0 git clone --depth 1 "$dataset_url" "$dataset_dir"
fi

log "Dataset commit: $(git -C "$dataset_dir" rev-parse HEAD)"
log "timing dataset_clone_seconds=$SECONDS"

export UAV_DATA_DIR="$repo_dir/data"
export UAV_OUTPUT_DIR="$repo_dir/outputs"
export UAV_DATASET_URL="$dataset_url"
export UAV_DATASET_NAME="$dataset_name"

install_start=$SECONDS
poetry check
# The GPU image already contains the CUDA-enabled PyTorch runtime. Installing
# the optional Poetry GPU group here would replace that stack with the generic
# PyPI build and can consume the container disk before training starts.
poetry install --without gpu --no-interaction --no-ansi
log "timing dependency_install_seconds=$((SECONDS - install_start))"
validation_start=$SECONDS
poetry run python -c 'import torch; assert torch.cuda.is_available(), "CUDA is not available in the GPU image"'
log "timing cuda_validation_seconds=$((SECONDS - validation_start))"
log "timing pre_training_seconds=$SECONDS"
# Create the artifact mount before training so improved checkpoints survive
# cancellation, even when the final copy step is never reached.
mkdir -p /outputs
export UAV_ARTIFACT_DIR=/outputs
poetry run python main.py --config
log "timing config_startup_seconds=$((SECONDS - validation_start))"
log "training_started"
poetry run python main.py --train

mkdir -p /outputs
if [ -d "$repo_dir/outputs" ]; then
    cp -a "$repo_dir/outputs/." /outputs/
fi

log "Training outputs copied to /outputs"
