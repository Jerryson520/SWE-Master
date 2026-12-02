# MiMo teacher rollouts for R2E-Gym

Run these commands from `R2E-Gym/`. Prepare the task roster in the R2E environment with PyArrow and the Docker Python SDK available. Collection and scoring use the isolated Python 3.12 environment described in [mimo-runtime](../../mimo-runtime/README.md).

## Prepare the 300 task pairs

Supply a local R2E-Gym-Subset dataset and the manifest of prepared agent/verifier image pairs. Set `R2E_IMAGE_MANIFEST` to the path of that manifest.

```bash
RUN="$HOME/teacher-rollouts/mimo-r2e-300x3"
.venv/bin/python scripts/prepare_mimo_r2e_tasks.py \
  --source "$HOME/swe_datasets/R2E-Gym-Subset" \
  --manifest "$R2E_IMAGE_MANIFEST" \
  --output "$RUN"
```

Preparation checks the original selection with seed 42, the dataset fingerprints and all 600 local images. `tasks300.jsonl` contains model-visible inputs. Keep `verifiers300.jsonl` and the image manifest on the host. Each agent task resets to the audited agent image's cleanup commit, and grading uses a separate verifier image.

## Collect and score

Set `LEAF_TEACHER_API_KEY` in the environment or supply `--credential-file`. The default file is `~/.config/r2e/deepseek_api_key`. If the ripgrep binary is installed outside `~/.cache/r2egym/ripgrep/15.1.0/rg`, set `MIMOAGENT_RG_PATH` to its path.

```bash
MIMO_PY=../mimo-runtime/.venv/bin/python
"$MIMO_PY" -u scripts/run_mimo_r2e_teacher.py --run "$RUN" \
  --config configs/teacher/mimo_deepseek_flash_r2e.yaml \
  --num-rollouts 3 --workers 20 --verify-workers 4
```

The launcher requires the run directory on the system filesystem. It runs native MiMo collection, audits the results and scores the exported patches in fresh, offline verifier containers. Generation artifacts include the MiMo trajectory, `model.patch` and a redacted HTTP request trace per rollout. `pipeline-status.json` records each phase. Scores are written to `verification-index.jsonl` and `verification-summary.json`.

Reuse the same run directory and configuration to resume. Completed units are skipped, and a grade is reused when its patch and verifier image match. Test failures count as reward 0. Infrastructure errors have a null reward. To try the pipeline first, supply `--tasks pilot-tasks.jsonl --generation pilot-generation --num-rollouts 1`.
