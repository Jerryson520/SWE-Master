# MiMo teacher rollouts for SWE-smith

The full roster contains 2,000 tasks with three rollouts per task. Use [mimo-runtime](../../mimo-runtime/README.md) for MiMo collection. SWE-smith roster preparation and scoring use the R2E environment with the [bundled SWE-smith package](../SWE-smith/), PyArrow and the Docker Python SDK installed.

## Prepare rosters

From `R2E-Gym/`, set `SWESMITH_AUDIT_DIR` to the local directory with the audited image and task manifests. The script uses the pinned SWE-smith dataset snapshot in the local Hugging Face cache. Supply `--hf-snapshot` if it is stored elsewhere.

```bash
export SWESMITH_TASK_DIR="$HOME/swe-smith-v3-data/mimo-teacher-2000-v1"
.venv/bin/python scripts/prepare_mimo_swesmith_tasks.py \
  --audit-dir "$SWESMITH_AUDIT_DIR" --output "$SWESMITH_TASK_DIR" \
  --count 2000 --seed 42
```

The task rosters contain model-visible inputs. Keep the verifier rosters on the host. The preflight checks that the dedicated Docker daemon has the referenced local image digests and its data directory resides on the image filesystem.

## Run a pilot, then the full batch

The launcher expects dedicated Linux services named `containerd-swesmith` and `docker-swesmith`. It mounts the image filesystem and starts these services if needed. Configure these settings for the host when the defaults differ.

| Setting | Default |
| --- | --- |
| `SWESMITH_IMAGE_MOUNT` | `/mnt/swe-smith` |
| `SWESMITH_IMAGE_MOUNT_UUID` | Optional expected UUID of the image filesystem |
| `SWESMITH_DOCKER_HOST` | `unix:///run/docker-swesmith.sock` |
| `SWESMITH_ROLLOUT_ROOT` | `teacher-rollouts/` on the image filesystem |
| `SWESMITH_TASK_DIR` | `~/swe-smith-v3-data/mimo-teacher-2000-v1` |
| `MIMOAGENT_RG_PATH` | `~/.cache/r2egym/ripgrep/15.1.0/rg` |
| `MIMO_PY` | `../mimo-runtime/.venv/bin/python` from the `R2E-Gym/` directory |
| `SCORE_PY` | `.venv/bin/python` from the `R2E-Gym/` directory |
| `LEAF_TEACHER_CREDENTIAL_FILE` | `~/.config/r2e/deepseek_api_key`, used when `LEAF_TEACHER_API_KEY` is unset |

```bash
bash scripts/launch_mimo_swesmith_teacher.sh pilot --foreground
SWESMITH_WORKERS=4 SWESMITH_SCORE_WORKERS=2 \
  bash scripts/launch_mimo_swesmith_teacher.sh 2000x3
```

The launcher prints the exact collection and scoring commands. Add `--show` to print them without starting the run, `--check` for infrastructure and input checks, or `--foreground` to skip tmux. The default behavior runs in a dedicated tmux server named after the run mode and saves output to `pipeline.log`.

Each rollout initializes a fresh, offline agent workspace for its task and exports the difference from that initial Git tree. The independent scorer checks the task's initialization receipt and applies the patch in a fresh verifier container. See `scoring/score-index.jsonl` for per-rollout scores and `scoring/score-summary.json` for totals. A valid failed test is scored 0 and an infrastructure error has a null reward.
