"""SWE-smith Git sanitization shared by offline audit and MiMo setup."""

from __future__ import annotations

import shlex
from typing import Literal

from .manifest import validate_instance_id

SWESMITH_SANITIZATION_VERSION = "swesmith-git-reinit-v1"


def build_swesmith_sanitize_command(
    instance_id: str, *, task_version: Literal["bug", "agent"] = "bug"
) -> str:
    """Replace all prepared refs with a single root commit in the disposable container.

    The audit checks the verifier's bug tree (~1, tests present). The agent
    starts at the prepared tip, after the upstream task's hidden-test removal.
    """
    if task_version not in {"bug", "agent"}:
        raise ValueError(f"unknown SWE-smith task version: {task_version!r}")
    ref = shlex.quote(f"refs/r2egym/instances/{validate_instance_id(instance_id)}")
    checkout = ref if task_version == "agent" else f"{ref}~1"

    # Remember the tracked paths before replacing .git. Forcing just those
    # paths preserves files that upstream tracks despite .gitignore. Keep
    # the original v3 audit staging behavior when no agent view is requested.
    remember = ""
    stage = "git add -A; "
    if task_version == "agent":
        remember = (
            'expected_tree=$(git rev-parse HEAD^{tree}); '
            'git ls-files -z > "$private_dir/tracked"; '
        )
        stage = (
            'xargs -0 -r git --literal-pathspecs add -f -- < "$private_dir/tracked"; '
            'test "$(git write-tree)" = "$expected_tree"; '
        )

    return (
        "set -euo pipefail; cd /testbed; "
        "test -d .git; test ! -L .git; test ! -f .git; "
        "test ! -e .git/objects/info/alternates; "
        'test ! -d .git/worktrees || test -z "$(find .git/worktrees -mindepth 1 -print -quit)"; '
        'private_dir=$(mktemp -d); trap \'rm -rf -- "$private_dir"\' EXIT; '
        f'git rev-parse --verify {ref}^{{commit}} > "$private_dir/old-shas"; '
        f'git rev-parse --verify {ref}~1^{{commit}} >> "$private_dir/old-shas"; '
        f'git rev-parse --verify {ref}~2^{{commit}} >> "$private_dir/old-shas"; '
        'git for-each-ref --format="%(objectname)" >> "$private_dir/old-shas"; '
        f"git checkout --detach {checkout}; git reset --hard {checkout}; git clean -fdq; "
        + remember
        + "rm -f /opt/r2egym/image-manifest.json /opt/r2egym/instances.txt; "
        "{ git config --global --get-regexp '^url\\..*\\.insteadof$' 2>/dev/null || true; } | "
        "cut -d' ' -f1 | while IFS= read -r key; do git config --global --unset-all \"$key\" || true; done; "
        "rm -rf .git; git init -q; git config core.logAllRefUpdates false; "
        + stage
        + "git -c user.name=R2EGym -c user.email=r2egym@localhost "
        "commit -q --allow-empty -m 'R2EGym task baseline'; git branch -M r2egym-baseline; "
        'test "$(git for-each-ref --format=\'%(refname)\')" = refs/heads/r2egym-baseline; '
        'test "$(git rev-list --parents -n 1 HEAD | wc -w)" -eq 1; '
        'test -z "$(git remote)"; test ! -d .git/logs; '
        "test ! -e .git/objects/info/alternates; test ! -d .git/worktrees; "
        'test -z "$(git status --porcelain)"; '
        'while IFS= read -r sha; do '
        'if git cat-file -e "$sha^{object}" 2>/dev/null; then exit 1; fi; '
        'done < "$private_dir/old-shas"'
    )
