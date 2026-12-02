"""Read-only preflight for a prepared SWE-smith roster and Docker daemon."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from mimo_dataset_common import load_public_tasks

GIB = 1024 ** 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Planned run directory (may not exist yet)")
    args = parser.parse_args()
    mount = Path(os.environ.get("SWESMITH_IMAGE_MOUNT", "/mnt/swe-smith")).resolve()
    socket = os.environ.get("SWESMITH_DOCKER_HOST", "unix:///run/docker-swesmith.sock")
    socket_path = socket.removeprefix("unix://")
    if not socket.startswith("unix:///"):
        parser.error("SWESMITH_DOCKER_HOST must name an absolute Unix socket")
    rows = load_public_tasks(args.tasks)
    if not all(row["dataset_type"] == "swesmith" for row in rows):
        parser.error("expected only SWE-smith rows")
    images = sorted({row["docker_image"] for row in rows})
    output = args.output.resolve()
    parent = next(path for path in (output, *output.parents) if path.exists())
    free = shutil.disk_usage(parent).free
    problems = []
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        problems.append(f"run directory is not writable: {parent}")
    if free < 20 * GIB:
        problems.append(f"run filesystem has less than 20 GiB available: {parent}")
    if os.environ.get("DOCKER_HOST") != socket or os.environ.get("DOCKER_CONTEXT"):
        problems.append(f"unset DOCKER_CONTEXT and set DOCKER_HOST={socket}")
    if not mount.is_mount():
        problems.append(f"image disk is not mounted at {mount}")
    elif shutil.disk_usage(mount).free < 20 * GIB:
        problems.append(f"image filesystem has less than 20 GiB available: {mount}")
    missing = []
    services = ("containerd-swesmith", "docker-swesmith")
    inactive = [name for name in services if subprocess.run(
        ["systemctl", "is-active", "--quiet", name], check=False).returncode]
    if inactive:
        problems.append("inactive dedicated services: " + ", ".join(inactive))
    # Do not contact a dormant socket: that could activate a service.
    if not inactive and mount.is_mount() and Path(socket_path).is_socket():
        cli = ["docker", "--host", socket]
        info = subprocess.run([*cli, "info", "--format", "{{.DockerRootDir}}"],
                              capture_output=True, text=True, timeout=30)
        if info.returncode or not Path(info.stdout.strip()).resolve().is_relative_to(mount):
            problems.append("dedicated Docker daemon unavailable or DockerRootDir outside image disk")
        else:
            for image in images:
                result = subprocess.run([*cli, "image", "inspect", image, "--format", "{{.Id}}"],
                                        capture_output=True, text=True, timeout=30)
                if result.returncode or not result.stdout.startswith("sha256:"):
                    missing.append(image)
    else:
        problems.append("dedicated image store is unavailable for local digest checks")
    if missing:
        problems.append(f"{len(missing)} required image digests unavailable")
    print(json.dumps({"tasks": len(rows), "image_groups": len(images),
                      "output_free_GiB": round(free / GIB, 1), "errors": problems,
                      "missing_images": missing}, indent=2))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
