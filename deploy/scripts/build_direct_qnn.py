#!/usr/bin/env python3
"""Build the direct GPU policy wrapper and bind previously converted QNN graphs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/k1_mocap"))
from k1_mocap.features import load_manifest
from k1_mocap.runtime import file_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--converted",
        type=Path,
        required=True,
        help="Directory with the converted model libraries and their build and lowering receipts",
    )
    parser.add_argument("--sdk", type=Path, default=Path("/opt/qcom/qirp-sdk"))
    args = parser.parse_args()
    config, contract = load_manifest(args.manifest)
    converted, sdk = args.converted.resolve(), args.sdk.resolve()
    lowering = json.loads((converted / "gpu-lowering.json").read_text())
    build = json.loads((converted / "build-receipt.json").read_text())
    if build["manifest_sha256"] != contract:
        parser.error("The converted model libraries were built for another manifest")
    paths = {}
    for model in ("actor", "encoder"):
        if (
            not lowering[model]["passed"]
            or lowering[model]["source_sha256"] != config["files"][model + ".onnx"]
        ):
            parser.error(f"{model} lowering belongs to another ONNX graph or failed parity")
        name = f"lib{model}.so"
        path = converted / name
        if file_sha(path) != build["files"][name]:
            parser.error(f"{name} changed since the QNN model build")
        paths[name] = path

    include = sdk / "include"
    if (include / "QNN").is_dir():
        include /= "QNN"
    backend = sdk / "lib/aarch64-oe-linux-gcc11.2/libQnnGpu.so"
    paths[backend.name] = backend
    if not backend.is_file():
        parser.error(f"Missing QNN SDK GPU backend: {backend}")
    wrapper = converted / "libk1_policy_qnn.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Wl,-z,noexecstack",
            "-Wl,--no-undefined",
            "-I" + str(include),
            "-I" + str(sdk / "share/QNN/converter/jni"),
            str(ROOT / "native/policy_qnn.cpp"),
            "-ldl",
            "-o",
            str(wrapper),
        ],
        check=True,
    )
    paths[wrapper.name] = wrapper
    files = {
        name: dict(
            path=str(path.relative_to(converted) if path.parent == converted else path), sha256=file_sha(path)
        )
        for name, path in paths.items()
    }
    bundle = converted / "direct_qnn_bundle.json"
    bundle.write_text(
        json.dumps(dict(schema_version=1, contract_sha256=contract, files=files), indent=2) + "\n"
    )
    print(bundle)


if __name__ == "__main__":
    main()
