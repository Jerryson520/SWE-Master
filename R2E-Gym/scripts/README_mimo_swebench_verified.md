# SWE-bench Verified with native MiMoAgent

Run from the repository root to install the locked MiMo Python 3.12 runtime and
R2E scoring environment. The latter includes the official SWE-bench 3.0.2
evaluator.

~~~bash
uv sync --project mimo-runtime --python 3.12 --locked --no-dev
uv sync --project R2E-Gym --python 3.11 --locked
cd R2E-Gym
~~~

## Task and scoring inputs

Create a model-visible task JSONL with six fields per row. Each row has
`instance_id`, `problem_statement`, `docker_image`, `base_commit`,
`cwd="/testbed"`, and `dataset_type="generic"`. Use an audited local agent
image with the specified Git commit available. Keep the full SWE-bench rows,
including `test_patch`, `FAIL_TO_PASS`, and `PASS_TO_PASS`, in a separate
host-only scoring JSONL. The official scoring images need to be local to the
Docker daemon. Set `DOCKER_HOST` if you use a non-default daemon.

## Collect and score

Set `MIMOAGENT_MODEL_NAME`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY` in the
process environment. Set `SWEBENCH_RUN_DIR` to the directory containing both
input rosters. Set `SWEBENCH_IMAGE_NAMESPACE` to the namespace of your existing
scoring images. Omit the `--namespace` option when they have no namespace.

~~~bash
MIMO_PY=../mimo-runtime/.venv/bin/python

"$MIMO_PY" scripts/run_mimo_swebench_verified.py \
  --tasks "$SWEBENCH_RUN_DIR/tasks.jsonl" \
  --config configs/mimo_swebench.yaml \
  --output "$SWEBENCH_RUN_DIR" --workers 20

.venv/bin/python scripts/score_mimo_swebench_verified.py \
  --dataset "$SWEBENCH_RUN_DIR/scoring-dataset.jsonl" \
  --predictions "$SWEBENCH_RUN_DIR/predictions.jsonl" \
  --output "$SWEBENCH_RUN_DIR/scoring" --run-id mimo-verified \
  --namespace "$SWEBENCH_IMAGE_NAMESPACE" --workers 20
~~~

The runner checks that the agent images and base commits are available and
writes `preflight.json`. Review any paths listed in its
`paths_requiring_review` field when auditing images. Generation uses the native
MiMo batch runner with `--skip-reward --export-patch`. The exporter verifies
each patch hash before writing `predictions.jsonl`.

Scoring delegates patch application, test execution, and grading to
`swebench.harness.run_evaluation`. It normalizes explicit legacy pytest
node ID/status lines before the official parser. The official run report,
`score-events.jsonl`, and `score-summary.json` record resolved tasks, empty
patches, and infrastructure errors. Use a new run ID and scoring output
directory when changing the predictions or scoring data.

For parallel generation against different model endpoints, use disjoint
task rosters and a separate output directory per process. Verify instance
IDs are unique when combining the resulting predictions.
