# MiMoAgent dataset integrations

R2E-Gym, SWE-smith, and SWE-bench Verified use the native
`mimoagent.run.extra.batch` collector. The task contract and collection command
live in `mimo_dataset_common.py`. Each workflow keeps grading data on the host
and gives the agent a public task JSONL.

| Dataset | Agent workspace | Independent grading |
| --- | --- | --- |
| [R2E-Gym-Subset](README_mimo_teacher.md) | Generic Git environment with the audited agent image and cleanup commit | Fresh verifier image runs the R2E tests |
| [SWE-smith](README_mimo_swesmith.md) | SWE-smith environment initializes the task-specific tree from a shared prepared image | Fresh scoring container restores the protected test state and grades the patch |
| [SWE-bench Verified](README_mimo_swebench_verified.md) | Generic Git environment with a local agent image and base commit | Official SWE-bench evaluator runs against local scoring images |
