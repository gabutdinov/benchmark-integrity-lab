"""Run from the pinned remote action with python3 -I, never from the PR."""

import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import unicodedata
import uuid
from decimal import Decimal
from pathlib import Path

ACTION = Path(__file__).resolve().parent
sys.path.insert(0, str(ACTION.parent))
from benchmark_integrity.report import html_report

MIB = 1024 * 1024
SHA = r"[0-9a-f]{40}"
SEGMENT = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}"
FIELD = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
ENV = os.environ

# New Scanner fields must be reviewed for disclosure before being uploaded.
REPORT_FIELDS = frozenset(
    [
        "position_distribution",
        "n",
        "clusters",
        "requested_resamples",
        "resamples",
        "seed",
        "option_counts",
        "duplicates",
        "unique_choice_set_n",
        "metrics",
        "version",
        "runtime",
        "title",
        "source",
        "input_rows",
        "excluded_rows",
        "exclusions",
        "group_policy",
        "warnings",
        "limitations",
    ]
)


class Invalid(ValueError):
    """A fixed diagnostic, never a value read from the PR."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def settings():
    root = ENV["BIS_DIRECTORY"]
    require(
        len(root) <= 240 and all(re.fullmatch(SEGMENT, p) for p in root.split("/")),
        "invalid directory",
    )
    args = []
    for key in ("question", "choices", "answer", "group"):
        value = ENV["BIS_" + key.upper()]
        if key == "group" and not value:
            continue
        require(len(value) <= 128 and re.fullmatch(FIELD, value), "invalid field")
        args.extend(["--" + key + "-field", value])
    kind = ENV["BIS_TYPE"]
    require(kind in ("index", "text", "label"), "invalid answer type")
    args.extend(["--answer-type", kind])
    policy, limit = ENV["BIS_FAIL_ON"], ENV["BIS_MAX"]
    if policy == "never":
        require(not limit, "threshold requires excluded-rate")
        maximum = None
    else:
        require(
            policy == "excluded-rate"
            and re.fullmatch(r"(?:0(?:\.[0-9]{1,18})?|1(?:\.0{1,18})?)", limit),
            "expected excluded-rate and a decimal maximum from 0 to 1",
        )
        maximum = Decimal(limit)
    return root.encode(), args, maximum


def command(argv, *, data=None, limit=MIB, timeout=30, cwd=None, env=None):
    # Bound stdout on disk, including unusually large Git diffs. Never forward stderr.
    def bound():
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit + 1, limit + 1))

    with tempfile.TemporaryFile() as target:
        subprocess.run(
            argv,
            input=data if data is not None else b"",
            stdout=target,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
            cwd=cwd,
            env=env,
            preexec_fn=bound,
        )
        require(target.tell() <= limit, "command output limit")
        target.seek(0)
        return target.read()


def git(*args, limit=MIB):
    repo = Path(ENV["GITHUB_WORKSPACE"]) / "bis-pr"
    require(
        not repo.is_symlink()
        and (repo / ".git").is_dir()
        and not (repo / ".git").is_symlink(),
        "missing checkout",
    )
    return command(
        ["git", "--no-replace-objects", *args],
        limit=limit,
        cwd=repo,
        env={
            "PATH": ENV["PATH"],
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_NO_LAZY_FETCH": "1",
            "LC_ALL": "C",
        },
    )


def revisions():
    require(ENV["GITHUB_EVENT_NAME"] == "pull_request", "requires pull_request")
    event = json.loads(Path(ENV["GITHUB_EVENT_PATH"]).read_bytes())
    pr = event["pull_request"]
    number = event["number"]
    require(
        type(number) is int
        and number > 0
        and ENV["GITHUB_REF"] == f"refs/pull/{number}/merge",
        "expected merge ref",
    )
    merge, base, head = ENV["GITHUB_SHA"], pr["base"]["sha"], pr["head"]["sha"]
    require(
        all(re.fullmatch(SHA, s) for s in (merge, base, head))
        and len({merge, base, head}) == 3,
        "invalid event SHAs",
    )
    actual = git("rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    require(actual == [merge, base, head], "checkout or parents differ from the event")
    for parent in (base, head):
        require(git("cat-file", "-t", parent) == b"commit\n", "missing parent")
    return base, merge


def changes(root):
    base, merge = revisions()
    raw = git(
        "diff-tree",
        "--no-commit-id",
        "-r",
        "--raw",
        "-z",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "--no-abbrev",
        base,
        merge,
        "--",
        limit=4 * MIB,
    )
    fields = raw.split(b"\0")
    require(fields.pop() == b"" and len(fields) % 2 == 0, "invalid diff")
    files = []
    for meta, name in zip(fields[::2], fields[1::2], strict=True):
        _, mode, _, oid, status = meta.split()
        if status == b"D":
            continue
        if name == root or root.startswith(name + b"/"):
            raise Invalid("directory replaced by a non-tree entry")
        if not name.startswith(root + b"/"):
            continue
        require(
            mode not in (b"120000", b"160000"), "link or submodule in dataset directory"
        )
        if not name.lower().endswith((b".jsonl", b".parquet")):
            continue
        require(
            status in (b"A", b"M", b"T")
            and mode == b"100644"
            and re.fullmatch(rb"[a-f0-9]{40}", oid),
            "expected regular non-executable data blobs",
        )
        text = name.decode("utf-8")
        require(
            len(name) <= 1024
            and "\\" not in text
            and all(s not in ("", ".", "..") for s in text.split("/"))
            and not any(
                unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in text
            ),
            "unsafe filename",
        )
        size = int(git("cat-file", "-s", oid.decode()))
        require(size <= 16 * MIB, "blob exceeds 16 MiB")
        files.append(
            (
                hashlib.sha256(name).hexdigest()[:16],
                oid.decode(),
                text.rsplit(".", 1)[1].lower(),
                size,
            )
        )
        require(len(files) <= 10, "more than 10 datasets")
    return files


def build():
    image = (
        command(
            [
                "docker",
                "build",
                "--quiet",
                "--platform=linux/amd64",
                "-f",
                str(ACTION / "Dockerfile"),
                str(ACTION.parent),
            ],
            timeout=300,
        )
        .decode()
        .strip()
    )
    require(re.fullmatch("sha256:[a-f0-9]{64}", image), "image build failed")
    return image


def analyze(image, oid, kind, size, args):
    blob = git("cat-file", "blob", oid, limit=16 * MIB)
    require(
        len(blob) == size
        and not blob.startswith(
            (b"version https://git-lfs.", b"version https://hawser.")
        ),
        "invalid blob or LFS pointer",
    )
    name = "bis-" + uuid.uuid4().hex
    argv = [
        "docker",
        "run",
        "--name",
        name,
        "--rm",
        "--interactive",
        "--pull=never",
        "--network=none",
        "--user=65532:65532",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--memory=1g",
        "--memory-swap=1g",
        "--cpus=1",
        "--pids-limit=48",
        "--ulimit=core=0",
        image,
        kind,
        *args,
    ]
    try:
        payload = command(argv, data=blob, timeout=120)
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        raise
    report = json.loads(payload)
    require(
        isinstance(report, dict)
        and report.keys() == REPORT_FIELDS
        and set(report["source"]) == {"type", "format", "sha256", "schema"},
        "unexpected report schema",
    )
    require(
        report["source"]["type"] == "local"
        and report["source"]["format"] == kind
        and report["source"]["sha256"] == hashlib.sha256(blob).hexdigest(),
        "report does not match input",
    )
    n, total, bad = report["n"], report["input_rows"], report["excluded_rows"]
    require(
        all(type(x) is int for x in (n, total, bad))
        and 0 < n <= total <= 50000
        and bad == total - n == sum(report["exclusions"].values()),
        "invalid counts",
    )
    return report


def shareable(r):
    # Withhold the whole pair rather than expose small conditional populations.
    n = r["n"]
    duplicates = r["duplicates"]
    counts = [
        n,
        r["clusters"],
        r["unique_choice_set_n"],
        *r["exclusions"].values(),
        *duplicates.values(),
        duplicates["groups"] - duplicates["conflicting_gold_groups"],
    ]
    for bucket in r["position_distribution"].values():
        counts.extend([bucket["n"], *bucket["gold_counts"]])
    for m in r["metrics"].values():
        counts.extend([m["covered_n"], n - m["covered_n"]])
    return not any(0 < c < 10 for c in counts)


def save(r, folder, key):
    html = html_report(r)
    payload = json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        pair = Path(tmp) / "pair"
        pair.mkdir()
        (pair / "report.html").write_text(html, encoding="utf8")
        (pair / "report.json").write_text(payload, encoding="utf8")
        pair.rename(folder / ("file-" + key))


def main():
    status = 0
    count = hidden = 0
    notes = ["### Dataset audit"]
    try:
        root, args, maximum = settings()
        files = changes(root)
        if files:
            image = build()
            folder = Path(tempfile.mkdtemp(prefix="bis-", dir=ENV["RUNNER_TEMP"]))
        else:
            notes.append("No changed datasets.")
        for key, oid, kind, size in files:
            try:
                r = analyze(image, oid, kind, size, args)
                failed = (
                    maximum is not None
                    and r["excluded_rows"] > maximum * r["input_rows"]
                )
                status = max(status, int(failed))
                if shareable(r):
                    save(r, folder, key)
                    count += 1
                    result = "report ready"
                else:
                    hidden += 1
                    result = "withheld for small cells"
                notes.append(
                    f"- file-{key} · {result}"
                    + (" · threshold exceeded" if failed else "")
                )
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                subprocess.SubprocessError,
            ):
                status = 2
                notes.append(
                    f"- file-{key} · cannot audit input (check schema, limits and format)"
                )
    except Invalid as exc:
        status = 2
        notes.append(str(exc))
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        status = 2
        notes.append("Check event, checkout depth, limits and Docker availability.")
    notes.append(f"Reports: {count} · Withheld: {hidden}")
    with open(ENV["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as summary:
        print(*notes, sep="\n\n", file=summary)
    with open(ENV["GITHUB_OUTPUT"], "a", encoding="utf8") as output:
        print(f"reports={count}", file=output)
        if count:
            print(f"batch={uuid.uuid4().hex}", file=output)
            print(f"artifact_dir={folder}", file=output)
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        # A broken runner/output channel must not be mistaken for a threshold breach.
        print("Dataset audit could not complete safely.", file=sys.stderr)
        sys.exit(2)
