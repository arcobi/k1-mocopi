"""Source-bound, parallel LAFAN1 retargeting through the exact K1 GMR bridge."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time

from . import gmr_soma
from .gmr_soma import build_core, diagnose, save_with_extras, sha256
from .robot import K1Model


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def source_plan(raw):
    files = sorted(Path(raw).glob("*.bvh"))
    if not files:
        raise ValueError("No LAFAN1 BVH recordings found")
    captures = {p.stem.rsplit("_", 1)[0] for p in files if p.stem.endswith("subject5")}
    families = {
        "walk": "walk",
        "run": "run",
        "sprint": "run",
        "dance": "dance",
        "aiming": "walk",
        "fallandgetup": "fall_or_recovery",
        "ground": "crawl",
        "obstacles": "step_over",
        "fight": "punch",
        "fightandsports": "other",
        "jumps": "jump",
        "multipleactions": "other",
        "push": "object_interaction",
        "pushandfall": "fall_or_recovery",
        "pushandstumble": "fall_or_recovery",
    }
    rows = []
    for p in files:
        if re.fullmatch(r"[A-Za-z]+\d+_subject[1-5]", p.stem) is None:
            raise ValueError("Unknown LAFAN source name: " + p.name)
        capture = p.stem.rsplit("_", 1)[0]
        theme = re.sub(r"\d+$", "", capture).lower()
        identity = "lafan1/" + p.stem
        rows.append(
            dict(
                id=hashlib.sha256(identity.encode()).hexdigest()[:20],
                source_motion_id=identity,
                capture_group="lafan1/" + capture,
                source_path=str(p.resolve()),
                source_sha256=sha256(p),
                split="test" if capture in captures else "train",
                family=families.get(theme, "other"),
                take_name=capture,
            )
        )
    return rows


def build_one(job):
    candidate, output, upstream, maximum = job
    output = Path(output)
    identifier = candidate["id"]
    begin = time.monotonic()
    if sha256(candidate["source_path"]) != candidate["source_sha256"]:
        raise ValueError("LAFAN source changed before conversion")
    robot = K1Model()

    def progress(tick, total, stage):
        write_json(
            output / "progress" / (identifier + ".json"),
            dict(
                source=candidate["source_motion_id"],
                stage=stage,
                control_ticks=tick,
                total_control_ticks=total,
                elapsed_seconds=time.monotonic() - begin,
            ),
        )

    progress(0, 0, "loading")
    clip = build_core(
        candidate["source_path"],
        robot,
        upstream,
        output / "bridge" / identifier,
        candidate,
        max_seconds=maximum,
        source_format="lafan1",
        progress=progress,
    )
    progress(len(clip.times), len(clip.times), "independent_500hz_audit")
    audit = diagnose(clip, robot, audit_hz=500)
    clip.metadata.update(
        recovery_audit=audit,
        kinematics_accepted=audit["accepted"],
        training_eligible=audit["accepted"] and candidate["split"] == "train",
        qualification_only=maximum is not None,
    )
    relative = Path("clips") / (identifier + ".npz")
    save_with_extras(clip, robot, output / relative)
    row = dict(
        candidate,
        source_format="lafan1",
        reference_path=str(relative),
        reference_sha256=sha256(output / relative),
        frames=len(clip.times),
        retargeted_seconds=float(clip.times[-1]),
        model_signature=robot.signature,
        retarget_version="upstream-gmr-lafan-exact-k1-v2",
        gmr_revision=gmr_soma.GMR_REVISION,
        recovery_audit=audit,
        kinematics_accepted=audit["accepted"],
        training_eligible=clip.metadata["training_eligible"],
        is_mirror=False,
        physics_qualified=False,
        qualification_only=maximum is not None,
        elapsed_seconds=time.monotonic() - begin,
    )
    write_json(output / "receipts" / (identifier + ".json"), row)
    progress(len(clip.times), len(clip.times), "complete")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gmr-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--max-seconds", type=float, help="Bounded technical qualification only")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.max_seconds is not None and args.max_seconds <= 0:
        raise ValueError("Invalid conversion budget")
    sources = source_plan(args.raw)
    identity = dict(
        version="lafan1-k1-conversion-v1",
        sources=sources,
        builder_sha256=sha256(__file__),
        adapter_sha256=sha256(gmr_soma.__file__),
        upstream_revision=gmr_soma.GMR_REVISION,
        model_signature=K1Model().signature,
        max_seconds=args.max_seconds,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    prior = args.output / "conversion-identity.json"
    if prior.exists() and json.loads(prior.read_text()) != identity:
        raise ValueError("Conversion identity changed; use a clean output directory")
    write_json(prior, identity)
    begin = time.monotonic()
    rows = []
    failures = {}
    pending = []
    for source in sources:
        receipt = args.output / "receipts" / (source["id"] + ".json")
        if receipt.exists():
            row = json.loads(receipt.read_text())
            if sha256(args.output / row["reference_path"]) != row["reference_sha256"]:
                raise ValueError("Completed retarget payload changed")
            rows.append(row)
        else:
            pending.append(
                (source, str(args.output.resolve()), str(args.gmr_root.resolve()), args.max_seconds)
            )

    def publish():
        summary = dict(
            version=identity["version"],
            source_count=len(sources),
            processed_sources=len(rows),
            failed_sources=len(failures),
            pending_sources=len(sources) - len(rows) - len(failures),
            complete=len(rows) + len(failures) == len(sources),
            workers=args.workers,
            qualification_only=args.max_seconds is not None,
            frames=sum(r["frames"] for r in rows),
            retargeted_seconds=sum(r["retargeted_seconds"] for r in rows),
            strict_geometry_accepted=sum(r["kinematics_accepted"] for r in rows),
            elapsed_seconds=time.monotonic() - begin,
            physics_qualified=False,
            failures=failures,
        )
        write_json(args.output / "summary.json", summary)
        temporary = args.output / "index.partial"
        temporary.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(rows, key=lambda r: r["id"]))
        )
        os.replace(temporary, args.output / "index.jsonl")
        return summary

    publish()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(build_one, job): job[0]["source_motion_id"] for job in pending}
        for future in as_completed(jobs):
            name = jobs[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                failures[name] = dict(error_type=type(exc).__name__, error=str(exc))
            print(json.dumps(publish()), flush=True)
    return 1 if failures else 0
