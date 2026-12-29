"""Export exact UFO actor/encoder/normalizer tensors from a pinned recovery save."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(source, output, source_sha256):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pinned = output.with_suffix(".source-pin")
    temporary = output.with_suffix(".partial")
    if pinned.exists() or temporary.exists():
        raise FileExistsError("Previous export is incomplete; inspect its pinned source")
    os.link(source, pinned)
    try:
        if sha(pinned) != source_sha256:
            raise ValueError("Recovery source SHA-256 differs from the selected milestone")
        saved = torch.load(pinned, map_location="cpu", weights_only=True, mmap=True)
        if saved.get("version") != "k1-ufo-fb-checkpoint-v1":
            raise ValueError("Expected a complete UFO FB recovery checkpoint")
        selected = {
            k: v.clone()
            for k, v in saved["model"].items()
            if k.startswith(("_actor.", "_backward_map.", "_obs_normalizer."))
        }
        if not all(
            any(k.startswith(prefix) for k in selected)
            for prefix in ("_actor.", "_backward_map.", "_obs_normalizer.")
        ):
            raise ValueError("Missing inference state")
        if any(not bool(torch.isfinite(v).all()) for v in selected.values()):
            raise ValueError("Nonfinite inference weights")
        result = {k: saved[k] for k in ("version", "config", "contract", "steps", "updates")}
        result.update(
            model=selected,
            inference_only=True,
            derivation=dict(
                source_sha256=source_sha256,
                source_size=pinned.stat().st_size,
                selection="Exact actor, backward map and observation normalizer; no dtype conversion",
            ),
        )
        torch.save(result, temporary)
        temporary.replace(output)
        receipt = dict(
            source_sha256=source_sha256,
            steps=result["steps"],
            updates=result["updates"],
            sha256=sha(output),
            size=output.stat().st_size,
            tensor_bytes=sum(v.numel() * v.element_size() for v in selected.values()),
            inference_only=True,
            output=str(output),
        )
        output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    finally:
        pinned.unlink()
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-sha256", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export(args.checkpoint, args.output, args.source_sha256), indent=2))
