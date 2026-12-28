"""Optional test-only Docker CLI stand-in for Linux without a daemon.

Run the actual scanner and worker in read-only mounts and a fresh network
namespace. This does not test image construction or Docker cgroups.
"""

import os
import resource
import sys
from pathlib import Path

image = "sha256:" + "a" * 64
args = sys.argv[1:]
if args[0] == "build":
    assert Path(args[-1]).name == "scanner"
    assert (Path(args[-1]) / "action/Dockerfile").is_file()
    print(image)
    sys.exit(0)
assert args[0] == "run" and image in args
for flag in (
    "--network=none",
    "--read-only",
    "--user=65532:65532",
    "--pids-limit=48",
    "--cpus=1",
    "--memory=1g",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--rm",
):
    assert flag in args
assert os.getuid() != 0
entry = Path(os.environ["GITHUB_ACTION_PATH"])
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
command = [
    "unshare",
    "--user",
    "--map-current-user",
    "--net",
    "--",
    "bwrap",
    "--die-with-parent",
    "--clearenv",
    "--setenv",
    "OPENBLAS_NUM_THREADS",
    "1",
    "--setenv",
    "LANG",
    "C.UTF-8",
    "--ro-bind",
    "/usr",
    "/usr",
    "--symlink",
    "usr/lib",
    "/lib",
    "--symlink",
    "usr/lib64",
    "/lib64",
    "--dev",
    "/dev",
    "--proc",
    "/proc",
    "--tmpfs",
    "/tmp",
    "--ro-bind",
    sys.prefix,
    "/env",
    "--ro-bind",
    str(entry.parent / "benchmark_integrity"),
    "/app/benchmark_integrity",
    "--ro-bind",
    str(entry / "worker.py"),
    "/app/worker.py",
]
if not sys.base_prefix.startswith("/usr/") and sys.base_prefix != "/usr":
    command.extend(["--ro-bind", sys.base_prefix, sys.base_prefix])
command.extend(
    [
        "--chdir",
        "/app",
        "--",
        "/env/bin/python",
        "-B",
        "/app/worker.py",
        *args[args.index(image) + 1 :],
    ]
)
os.execvp(command[0], command)
