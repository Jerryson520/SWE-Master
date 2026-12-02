"""Write tool: create or overwrite a file with the given contents.

Content is staged via env.copy_to, then written by the container user.
New files use the container umask; existing files keep their inode and metadata.
"""

import os
import posixpath
import shlex
import tempfile
from typing import Any

from mimoagent.tools.base import BaseTool, ToolException, ToolOutput


class WriteTool(BaseTool):
    """Create or overwrite a file with the specified contents."""

    @property
    def name(self) -> str:
        return "Write"

    @property
    def description(self) -> str:
        return """Writes a file to the local filesystem.

Usage:
- This tool will overwrite the existing file if there is one at the provided path.
- If this is an existing file, you MUST use the Read tool first to read the file's contents. This tool will fail if you did not read the file first.
- Prefer the Edit tool for modifying existing files — it only sends the diff. Only use this tool to create new files or for complete rewrites.
- NEVER create documentation files (*.md) or README files unless explicitly requested by the User.
- Parent directories are created as needed.
- `file_path` must be absolute (start with `/`)."""

    def get_function_parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The absolute path to the file to write (must be absolute, not relative)",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
            "required": ["file_path", "content"],
        }

    def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
        env = (context or {}).get("env")
        if not env:
            raise ToolException("No environment provided for write execution")
        if not isinstance(params, dict):
            raise ToolException(f"Parameters must be a dictionary, got {type(params).__name__}")

        file_path = params.get("file_path")
        if not file_path:
            raise ToolException("Missing required parameter: file_path")
        if not file_path.startswith("/"):
            raise ToolException(f"file_path must be absolute (start with /), got: {file_path}")

        content = params.get("content")
        if content is None:
            raise ToolException("Missing required parameter: content")

        if not isinstance(content, str):
            raise ToolException("content must be a string")

        # The staging directory is created by the container user. Never copy
        # the host temporary file directly onto the destination: its ownership
        # and 0600 mode can break subsequent writes in sticky directories.
        staging = env.execute("mktemp -d /tmp/mimo_write_XXXXXXXXXX")
        remote_dir = staging.get("output", "").strip()
        if staging.get("returncode", 1) != 0 or not remote_dir.startswith("/tmp/mimo_write_") or "\n" in remote_dir:
            raise ToolException("Failed to create container staging directory")
        try:
            with tempfile.TemporaryDirectory(prefix="mimo_write_") as local_dir:
                local_path = os.path.join(local_dir, "content")
                with open(local_path, "w", encoding="utf-8", newline="") as f:
                    f.write(content)
                # The private 0700 directory protects host contents; 0644 lets
                # a different container UID read the transferred payload.
                os.chmod(local_path, 0o644)
                env.copy_to(local_path, remote_dir + "/content")

            target = shlex.quote(file_path)
            payload = shlex.quote(remote_dir + "/content")
            parent = shlex.quote(posixpath.dirname(file_path))
            script = f"""
set -e
target={target}
mkdir -p -- {parent}
if [ -e "$target" ] || [ -L "$target" ]; then
    if [ ! -f "$target" ]; then
        printf '%s\n' 'Write target is not a regular file' >&2
        exit 1
    fi
    action=overwritten
    # nocreat omits O_CREAT, avoiding protected_regular for existing /tmp
    # files owned by another UID. Normal write permissions still apply.
    dd if={payload} of="$target" conv=nocreat status=none
else
    action=created
    # noclobber prevents a racing creator from being silently overwritten.
    (set -C; cat -- {payload} > "$target")
fi
cmp -s -- {payload} "$target"
lines=$(wc -l < "$target")
printf 'File %s successfully: %s (%s lines)\n' "$action" "$target" "$lines"
printf '%s\n' 'First few lines:'
head -n 10 -- "$target" | nl -ba
"""
            result = env.execute(script)
            output = result.get("output", "").strip()
            return ToolOutput(output=output, success=result.get("returncode", 1) == 0)
        except Exception as e:
            raise ToolException(f"Failed to write file to environment: {e}") from e
        finally:
            try:
                env.execute("rm -rf -- " + shlex.quote(remote_dir))
            except Exception:
                pass
