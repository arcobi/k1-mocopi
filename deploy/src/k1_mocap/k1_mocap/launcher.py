"""Replace and clean up this checkout's owned process groups, never port owners."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import time
import uuid
from .lifecycle import die_with_parent


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[19], int(fields[2]), fields[0]
    except (OSError, IndexError):
        return None


def read_record(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def signal_owner(record):
    pid = record.get("pid", 0)
    current = identity(pid)
    if current is not None and current[0] == record.get("start"):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def signal_group(record, sig):
    group, token = record.get("child_pid"), record.get("token")
    if not group or not token:
        return False
    members = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        current = identity(int(path.name))
        if current is None or current[1] != group or current[2] == "Z":
            continue
        try:
            environment = (path / "environ").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            return False
        if f"K1_RUN_TOKEN={token}".encode() not in environment:
            return False
        members.append(path)
    if not members:
        return False
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    return True


def clean_group(record):
    if signal_group(record, signal.SIGTERM):
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not signal_group(record, 0):
                return
            time.sleep(0.05)
        signal_group(record, signal.SIGKILL)


def docker_command(args):
    result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=4.0)
    if result.returncode:
        if "No such container" in result.stderr or "No such object" in result.stderr:
            return None
        raise RuntimeError(f"Cannot verify owned container cleanup: {result.stderr.strip()}")
    return result.stdout


def clean_container(record):
    if not record.get("container"):
        return
    data = docker_command(["inspect", "--type", "container", "--format", "{{json .}}", record["container"]])
    if data is None:
        return
    container = json.loads(data)
    labels = container["Config"].get("Labels") or {}
    expected = {f"k1-mocap.{name}": record[name] for name in ("scope", "key", "token")}
    if any(labels.get(name) != value for name, value in expected.items()):
        raise RuntimeError("Container ownership labels differ; refusing removal")
    docker_command(["stop", "--time", "2", container["Id"]])
    docker_command(["rm", "-f", container["Id"]])


def clean_owned(record):
    try:
        clean_container(record)
    finally:
        clean_group(record)
    # A Docker client can have been creating its container during the first check.
    clean_container(record)


def run(directory, key, command, *, container=False, scope=""):
    path = directory / f"{key}.json"
    with path.open("a+") as lock:
        deadline = time.monotonic() + 25.0
        signalled = False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                old = read_record(path)
                if old and not signalled:
                    signal_owner(old)
                    signalled = True
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Previous {key} run has not released its ownership lock")
                time.sleep(0.05)
        clean_owned(read_record(path))
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        token = uuid.uuid4().hex
        parent = os.getpid()
        record = dict(
            pid=parent, start=identity(parent)[0], child_pid=None, token=token, scope=scope, key=key
        )
        if container:
            if command[:2] != ["docker", "run"]:
                raise ValueError("--container requires a docker run command")
            record["container"] = f"k1-mocap-{scope}-{key}-{token[:12]}"
            labels = [
                item
                for name in ("scope", "key", "token")
                for item in ("--label", f"k1-mocap.{name}={record[name]}")
            ]
            command = command[:2] + ["--name", record["container"], *labels] + command[2:]

        def save():
            lock.seek(0)
            lock.truncate()
            lock.write(json.dumps(record))
            lock.flush()

        save()
        process = None
        try:
            process = subprocess.Popen(
                command,
                start_new_session=True,
                env=dict(os.environ, K1_RUN_TOKEN=token),
                preexec_fn=lambda: die_with_parent(parent),
            )
            record["child_pid"] = process.pid
            save()
            while process.poll() is None and not stopping:
                time.sleep(0.05)
        finally:
            try:
                clean_owned(record)
            finally:
                if process is not None:
                    process.wait(timeout=2.0)
        return process.returncode if not stopping else 0


def private_directory(path):
    path.mkdir(exist_ok=True, mode=0o700)
    metadata = path.lstat()
    if metadata.st_uid != os.getuid() or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"Unsafe run ownership directory: {path}")
    if metadata.st_mode & 0o077:
        path.chmod(0o700)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="input")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--container", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.key):
        parser.error("Invalid run key")
    root = Path(os.environ.get("K1_MOCAP_ROOT", Path(__file__).resolve().parents[3])).resolve()
    scope = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    if os.environ.get("K1_RUN_DIR"):
        directory = private_directory(Path(os.environ["K1_RUN_DIR"]))
    else:
        base = private_directory(Path(f"/tmp/k1-mocap-{os.getuid()}"))
        directory = private_directory(base / scope)
    if args.stop:
        for path in directory.glob("*.json"):
            with path.open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    signal_owner(read_record(path))
                    deadline = time.monotonic() + 25.0
                    while True:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise RuntimeError(f"{path.stem} did not stop within 25 seconds")
                            time.sleep(0.05)
                    clean_owned(read_record(path))
                else:
                    clean_owned(read_record(path))
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required")
    return run(directory, args.key, command, container=args.container, scope=scope)


if __name__ == "__main__":
    raise SystemExit(main())
