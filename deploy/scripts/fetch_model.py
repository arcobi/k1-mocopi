#!/usr/bin/env python3
"""Download pinned FP32 ONNX policy graphs from Hugging Face and verify SHA-256 digests."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

DEFAULT_REPO = "arcobi/k1-ufo-policy"
DEFAULT_REVISION = "main"


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repository ID")
    p.add_argument("--revision", default=DEFAULT_REVISION, help="Hugging Face revision/branch")
    p.add_argument("--manifest", type=Path, default=root / "config/policy_manifest.json")
    p.add_argument("--output", type=Path, default=root / "models/ufo")
    args = p.parse_args()

    pin, model = args.manifest, args.output
    model.mkdir(parents=True, exist_ok=True)
    for filename, digest in json.loads(pin.read_text())["files"].items():
        path = model / filename
        if path.exists() and file_sha(path) == digest:
            continue
        url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{filename}"
        temporary = path.with_suffix(".download")
        print(f"Downloading {url} -> {path}")
        urllib.request.urlretrieve(url, temporary)
        if file_sha(temporary) != digest:
            temporary.unlink()
            raise ValueError("Downloaded graph SHA-256 mismatch: " + filename)
        temporary.replace(path)
    (model / "manifest.json").write_bytes(pin.read_bytes())
    print("Verified encoder and actor ready: " + str(model))


if __name__ == "__main__":
    main()
