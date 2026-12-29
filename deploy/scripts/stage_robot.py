#!/usr/bin/env python3
"""Prepare an offline, hash-verified robot bundle; deploy only with an explicit host."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


DEFAULT_MANIFEST = "models/ufo/manifest.json"


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(root, output, manifest):
    root, output, manifest = root.resolve(), output.resolve(), manifest.resolve()
    relative_manifest = manifest.relative_to(root).as_posix()
    config = json.loads(manifest.read_text())
    graphs = [manifest.parent / name for name in ("actor.onnx", "encoder.onnx")]
    for graph in graphs:
        if file_sha(graph) != config["files"][graph.name]:
            raise ValueError(f"{graph.name} differs from its manifest")
    tracked = (
        subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True)
        .stdout.decode()
        .split("\0")
    )
    paths = {name for name in tracked if name and (root / name).is_file()}
    paths.update(path.relative_to(root).as_posix() for path in [manifest, *graphs])
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True
    )
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    output.mkdir(parents=True, exist_ok=False)
    try:
        checksums = {}
        for name in sorted(paths):
            source = root / name
            if source.is_symlink():
                raise ValueError(f"Bundle source must be a regular file: {name}")
            destination = output / "payload" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            checksums[name] = file_sha(destination)
        receipt = dict(
            schema_version=1,
            created=datetime.now().astimezone().isoformat(),
            source_revision=revision.stdout.strip() if revision.returncode == 0 else None,
            tracked_changes=dirty.strip(),
            manifest=relative_manifest,
            checkpoint_steps=config.get("checkpoint_steps"),
            files=checksums,
            deployed=False,
            hardware_started=False,
        )
        (output / "bundle.json").write_text(json.dumps(receipt, indent=2) + "\n")
        verify(output)
    except Exception:
        shutil.rmtree(output)
        raise
    return receipt


def verify(bundle):
    receipt = json.loads((bundle / "bundle.json").read_text())
    payload = bundle / "payload"
    actual = {p.relative_to(payload).as_posix() for p in payload.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != set(receipt["files"]):
        raise ValueError("Bundle file inventory changed")
    for name, expected in receipt["files"].items():
        path = payload / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(payload.resolve())
            or file_sha(path) != expected
        ):
            raise ValueError(f"Bundle checksum mismatch: {name}")
    manifest = payload / receipt["manifest"]
    config = json.loads(manifest.read_text())
    for name in ("actor.onnx", "encoder.onnx"):
        if file_sha(manifest.parent / name) != config["files"][name]:
            raise ValueError(f"{name} differs from its manifest")
    return receipt


def deploy(host, folder, bundle):
    verify(bundle)
    ssh = "ssh -o ControlMaster=auto -o ControlPersist=600 -o ControlPath=/tmp/k1-mocap-ssh-%r-%h-%p -o ServerAliveInterval=5 -o ServerAliveCountMax=3"
    subprocess.run(ssh.split() + [host, "mkdir -p " + folder], check=True)
    cmd = ["rsync", "-az", "--delete", "-e", ssh]
    # Preserve robot-local environments, SDKs and evidence across source updates.
    for pattern in (
        ".git/",
        ".venv*/",
        "build*/",
        "install*/",
        "log*/",
        "artifacts/",
        "vendor/qnn/",
        "vendor/onnxruntime-*/",
        "vendor/.downloads/",
        "__pycache__/",
        "*.egg-info/",
        ".pytest_cache/",
    ):
        cmd += ["--exclude", pattern]
    subprocess.run(cmd + [str(bundle / "payload") + "/", host + ":" + folder + "/"], check=True)
    subprocess.run(ssh.split() + [host, "cd " + folder + " && bash scripts/bootstrap.sh robot"], check=True)
    print("Staged and built. Hardware control was not started.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", nargs="?", help="Explicit deployment destination; omit for local preparation")
    p.add_argument("--folder", default="k1-mocap")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, help="New local bundle directory")
    p.add_argument("--bundle", type=Path, help="Existing prepared bundle to verify or deploy")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Forbid any robot connection (also the default without a host)",
    )
    args = p.parse_args()
    if args.prepare_only and args.host:
        p.error("--prepare-only cannot be combined with a host")
    if args.host and (
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", args.host)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", args.folder)
    ):
        p.error("Use an SSH host/alias and a simple folder name")
    if args.host and not args.bundle:
        p.error("Deploy a reviewed local bundle with --bundle; first prepare without a host")
    if args.bundle and args.output:
        p.error("--bundle and --output are mutually exclusive")
    root = Path(__file__).resolve().parents[1]
    if args.bundle:
        bundle = args.bundle.resolve()
        receipt = verify(bundle)
    else:
        bundle = (
            args.output or root / "artifacts/deployment/neutral" / datetime.now().strftime("%Y%m%d-%H%M%S")
        ).resolve()
        receipt = prepare(root, bundle, root / args.manifest)
    print(
        f"Verified {len(receipt['files'])} files; checkpoint {receipt['checkpoint_steps']}; bundle: {bundle}"
    )
    if args.host:
        deploy(args.host, args.folder, bundle)
    else:
        print("Local preparation only. No SSH, copy to robot, build on robot, or hardware start.")


if __name__ == "__main__":
    main()
