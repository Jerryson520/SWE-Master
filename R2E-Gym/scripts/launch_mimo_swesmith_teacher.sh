#!/usr/bin/env bash

prepare_run() {
    umask 077
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    mode=${1:-2000x3}
    case "$mode" in
        2000x3|full) label=2000x3; stem=2000; samples=3; workers=60; graders=50 ;;
        sample50) label=50x3; stem=50; samples=3; workers=25; graders=4 ;;
        pilot) label=pilot; stem=pilot; samples=1; workers=1; graders=1 ;;
        *) echo "usage: $0 [2000x3|sample50|pilot] [--show|--check|--foreground]" >&2; exit 2 ;;
    esac
    action=${2:-start}
    case "$action" in start|--show|--check|--foreground|--worker) ;; *) echo "Unknown action: $action" >&2; exit 2 ;; esac
    mount=${SWESMITH_IMAGE_MOUNT:-/mnt/swe-smith}
    export DOCKER_HOST="${SWESMITH_DOCKER_HOST:-unix:///run/docker-swesmith.sock}"
    unset DOCKER_CONTEXT
    export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
    export MIMOAGENT_RG_PATH="${MIMOAGENT_RG_PATH:-$HOME/.cache/r2egym/ripgrep/15.1.0/rg}"
    export TOKENIZERS_PARALLELISM=false
    mimo="${MIMO_PY:-$PWD/../mimo-runtime/.venv/bin/python}"
    score="${SCORE_PY:-$PWD/.venv/bin/python}"
    config="$PWD/configs/teacher/mimo_deepseek_flash_swesmith.yaml"
    data="${SWESMITH_TASK_DIR:-$HOME/swe-smith-v3-data/mimo-teacher-2000-v1}"
    run="${SWESMITH_ROLLOUT_ROOT:-$mount/teacher-rollouts}/mimo-swesmith-${label}-v1"
    credential_file="${LEAF_TEACHER_CREDENTIAL_FILE:-$HOME/.config/r2e/deepseek_api_key}"
    workers=${SWESMITH_WORKERS:-$workers}
    graders=${SWESMITH_SCORE_WORKERS:-$graders}
    session="swesmith-teacher-${label}"
    if [[ $stem == 50 ]]; then
        tasks="$run/manifests/tasks50.jsonl"
        verifiers="$run/manifests/verifiers50.jsonl"
    elif [[ $stem == pilot ]]; then
        tasks="$data/pilot-tasks.jsonl"
        verifiers="$data/pilot-verifiers.jsonl"
    else
        tasks="$data/tasks2000.jsonl"
        verifiers="$data/verifiers2000.jsonl"
    fi

    # MiMo's native collector: src/mimoagent/run/extra/batch.py
    collect=(
        "$mimo" -u -m mimoagent.run.extra.batch
        --config "$config"
        --dataset "$tasks"
        --output "$run/generation"
        --num-rollouts "$samples"
        --workers "$workers"
        --skip-reward --export-patch
    )
    # Independent scoring of the patches written by the collector.
    grade=(
        "$score" -u scripts/score_mimo_swesmith_rollouts.py
        --generation "$run/generation"
        --verifiers "$verifiers"
        --output "$run/scoring"
        --num-rollouts "$samples"
        --workers "$graders"
    )
}

run_worker() {
    exec 9>"$run/.launch.lock"
    flock -n 9
    export LEAF_TEACHER_API_KEY="${LEAF_TEACHER_API_KEY:-$(cat -- "$credential_file")}"
    [[ -n $LEAF_TEACHER_API_KEY ]]
    "${collect[@]}"
    "${grade[@]}"
}

# The detached shell sources these functions after the foreground check succeeds.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    return 0
fi

set -euo pipefail
prepare_run "$@"
printf 'Working directory: %s\nCollect: ' "$PWD"
printf '%q ' "${collect[@]}"
printf '\nScore: '
printf '%q ' "${grade[@]}"
printf '\n'
[[ $action != --show ]] || exit 0
mountpoint -q "$mount" || sudo -n mount "$mount"
if [[ -n ${SWESMITH_IMAGE_MOUNT_UUID:-} && $(findmnt --mountpoint "$mount" -n -o UUID) != "$SWESMITH_IMAGE_MOUNT_UUID" ]]; then
    echo "Unexpected filesystem UUID at $mount" >&2
    exit 1
fi
for service in containerd-swesmith docker-swesmith; do
    systemctl is-active --quiet "$service" || sudo -n systemctl start "$service"
done
if [[ $action == start ]] && tmux -L "$session" has-session -t "=$session" 2>/dev/null; then
    echo "Already running: $session ($run/pipeline.log)"
    exit 0
fi
[[ -s "$config" && -s "$verifiers" && -x "$MIMOAGENT_RG_PATH" && -x "$mimo" ]]
[[ -n ${LEAF_TEACHER_API_KEY:-} || -s "$credential_file" ]]
"$score" scripts/check_mimo_swesmith.py --tasks "$tasks" --output "$run"
[[ $action != --check ]] || exit 0
mkdir -p "$run"
if [[ $action == start ]]; then
    # Use a dedicated server so settings inherit the launcher's environment.
    tmux -L "$session" new-session -d -s "$session" bash -c '
        set -euo pipefail
        exec >>"$3" 2>&1
        source "$1"
        prepare_run "$2" --worker
        run_worker
    ' bash "$PWD/scripts/launch_mimo_swesmith_teacher.sh" "$mode" "$run/pipeline.log"
    echo "Started $session; log: $run/pipeline.log"
    exit 0
fi
run_worker
