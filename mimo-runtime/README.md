# MiMoAgent runtime for teacher rollouts

This Python 3.12 environment is shared by the R2E-Gym and SWE-smith teacher
collectors. The package is installed from the vendored source in
[`R2E-Gym/src/mimoagent`](../R2E-Gym/src/mimoagent).

From the repository root, install the locked dependencies and verify the CLI:

```bash
uv sync --project mimo-runtime --python 3.12 --locked --no-dev
mimo-runtime/.venv/bin/python -m mimoagent.run.extra.batch --help
```

The teacher flows use prepared local Docker images. Roster preparation and
SWE-smith grading also use the R2E Python environment. See the dataset-specific
commands and inputs:

- [R2E-Gym teacher rollouts](../R2E-Gym/scripts/README_mimo_teacher.md)
- [SWE-smith teacher rollouts](../R2E-Gym/scripts/README_mimo_swesmith.md)
- [SWE-bench Verified evaluation](../R2E-Gym/scripts/README_mimo_swebench_verified.md)

To grade with a separate image, the teacher collectors invoke the native batch
runner with `--skip-reward --export-patch`. The batch runner saves each
trajectory, patch and request trace for the independent grader. The two guides
show how to keep verifier inputs on the host and resume a run using the same
output directory.

MiMoAgent is distributed under its [MIT license](LICENSE.md). The pinned
upstream revision and third-party material are listed in [NOTICE](NOTICE).
