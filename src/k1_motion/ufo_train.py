"""Bounded, resumable UFO-FB collection and optimization over native K1 worlds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from .ufo_agent import build_agent, upstream_path, save_checkpoint, load_checkpoint, continue_checkpoint
from .ufo_env import create_env, expert_clips
from .ufo_replay import CompactReplay, MotionReplay
from .ufo_evaluation import evaluate_training_motions
from .ufo_backend import torch_backend


def source_contract():
    package = Path(__file__).resolve().parent
    names = (
        "ufo_agent.py",
        "ufo_backend.py",
        "ufo_env.py",
        "ufo_reset.py",
        "ufo_contact.py",
        "ufo_rewards.py",
        "ufo_observations.py",
        "ufo_kinematics.py",
        "ufo_evaluation.py",
        "ufo_replay.py",
        "ufo_train.py",
        "ufo_data_transition.py",
        "joint_tracking_newton.py",
        "joint_tracking_multigpu.py",
        "newton_training_contract.py",
        "joint_tracking_kernels.py",
        "gpu_ipc.py",
        "joint_reference.py",
        "joint_reference_gpu.py",
        "math3d.py",
        "robot.py",
        "actuators.py",
    )
    return {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in names}


def _write(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def finite_model(agent):
    tensors = list(agent._model.parameters())
    flags = torch.stack([torch.isfinite(value).all() for value in tensors])
    if not bool(flags.all()):
        raise FloatingPointError("Nonfinite UFO model; retain last valid checkpoint")
    for name in agent.optimizer_dict:
        optimizer = getattr(agent, name)
        flags = [
            torch.isfinite(v).all()
            for s in optimizer.state.values()
            for v in s.values()
            if isinstance(v, torch.Tensor)
        ]
        if flags and not bool(torch.stack(flags).all()):
            raise FloatingPointError("Nonfinite UFO optimizer: " + name)


def training_pending(steps, target, elapsed, minimum, until_stopped=False):
    """The minimum duration can extend a normal budget; it never cuts training short."""
    return until_stopped or steps < target or elapsed < minimum


def checkpoint_due(steps, updates, last_save, seconds_since_save, *, checkpoint_every, checkpoint_seconds):
    if updates == 0:
        return False
    if checkpoint_seconds > 0:
        return seconds_since_save >= checkpoint_seconds
    return last_save == 0 or steps - last_save >= checkpoint_every


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--admission", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--steps", type=int, default=192000000, help="Total transitions including a resumed prefix"
    )
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-capacity", type=int, default=5120000)
    p.add_argument("--episode-ticks", type=int, default=500)
    p.add_argument(
        "--minimum-training-seconds",
        type=float,
        default=0,
        help="Extend the normal transition budget until this training duration; no wall-time cutoff",
    )
    p.add_argument(
        "--until-stopped",
        action="store_true",
        help="Continue until an explicit stop, without a transition or duration cutoff",
    )
    p.add_argument("--history", type=int, default=4)
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--updates-per-tick", type=int, default=16)
    p.add_argument("--seed-steps", type=int, default=10240)
    p.add_argument("--checkpoint-every", type=int, default=320000)
    p.add_argument(
        "--checkpoint-seconds",
        type=float,
        default=0,
        help="Wall-clock save interval; overrides step saves and the early seed save; final save always retained",
    )
    p.add_argument("--gain-profile", choices=("htwk", "booster-train"), default="htwk")
    p.add_argument("--compile-mode", choices=("reduce-overhead", "max-autotune"), default="reduce-overhead")
    p.add_argument("--action-scale", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=3200000)
    p.add_argument(
        "--qualify-evaluation",
        action="store_true",
        help="Run a bounded tracking evaluation before learner qualification",
    )
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--single-gpu", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eager", action="store_true", help="Bounded correctness qualification only")
    p.add_argument("--amp", action="store_true", help="Experimental upstream BF16 neural operations")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--continue-from",
        type=Path,
        help="Preserve the learner while replacing corrected reference data and clearing its old replay",
    )
    p.add_argument(
        "--parent-sha256", help="Exact full parent checkpoint SHA256 required for a data transition"
    )
    p.add_argument(
        "--qualify-runtime",
        action="store_true",
        help="Explicit bounded native-runtime qualification; never production admission",
    )
    return p


def validate_arguments(args):
    if args.continue_from is not None:
        if args.resume or args.parent_sha256 is None or len(args.parent_sha256) != 64:
            raise ValueError("Continuation needs an exact parent hash and a fresh output")
    elif args.parent_sha256 is not None:
        raise ValueError("Parent hash requires --continue-from")
    if (
        args.steps < 1
        or args.episode_ticks != 500
        or args.eval_every < 1
        or args.history != 4
        or not np.isfinite(args.minimum_training_seconds)
        or args.minimum_training_seconds < 0
        or args.num_envs < 1
        or args.updates_per_tick < 1
        or args.seed_steps < 0
        or args.checkpoint_every < 1
        or not np.isfinite(args.checkpoint_seconds)
        or args.checkpoint_seconds < 0
        or args.replay_capacity % args.num_envs
    ):
        raise ValueError("Invalid UFO transition, optimization or replay budget")
    if args.eager and (args.steps > 65536 or args.minimum_training_seconds > 0 or args.until_stopped):
        raise ValueError("Eager mode is limited to short correctness qualification")
    if args.qualify_runtime and (
        args.steps > 65536 or args.num_envs > 1024 or args.until_stopped or args.minimum_training_seconds > 0
    ):
        raise ValueError("Runtime qualification must be a bounded short run with at most 1024 worlds")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_arguments(args)
    backend = torch_backend()
    if not args.single_gpu and torch.cuda.device_count() < 2:
        raise RuntimeError("Two-device training requires two visible GPUs; select --single-gpu explicitly")
    checkpoint = args.output / "checkpoint.pt"
    if args.resume != checkpoint.exists():
        raise ValueError("Resume must select an existing checkpoint; fresh output must be empty")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Fresh training requires an unused output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    manifest = upstream_path()
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    _write(
        args.output / "launch.json",
        dict(
            config=run_config,
            upstream=manifest,
            sources=source_contract(),
            torch=torch.__version__,
            hip=torch.version.hip,
            cuda=torch.version.cuda,
            backend=backend,
            devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        ),
    )
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = None
    try:
        env = create_env(
            args.library,
            args.admission,
            num_envs=args.num_envs,
            history=args.history,
            action_scale=args.action_scale,
            secondary_device=None if args.single_gpu else "cuda:1",
            seed=args.seed,
            episode_ticks=args.episode_ticks,
            require_training_admission=not args.qualify_runtime,
            gain_profile=args.gain_profile,
        )
        expert = MotionReplay(expert_clips(env), seq_length=8, device="cuda:0")
        env.reset_sampler = expert
        agent = build_agent(
            device="cuda",
            compile=not args.eager,
            amp=args.amp,
            width=args.width,
            layers=args.layers,
            batch_size=args.batch_size,
            history=args.history,
            compile_mode=args.compile_mode,
        )
        replay = CompactReplay(
            args.replay_capacity,
            args.num_envs,
            args.history,
            "cuda:0",
            aux_rewards=tuple(agent.cfg.aux_rewards),
            secondary_device=None if args.single_gpu else "cuda:1",
        )
        buffers = {"train": replay, "expert_slicer": expert}
        contract = dict(
            environment=env.contract,
            upstream_revision=manifest["revision"],
            sources=source_contract(),
            seed=args.seed,
            updates_per_tick=args.updates_per_tick,
            seed_steps=args.seed_steps,
            expert_sampling=expert.sampling,
            expert_source_weights=expert.source_weights,
            eval_every=args.eval_every,
            minimum_training_seconds=args.minimum_training_seconds,
            until_stopped=args.until_stopped,
            framework=dict(
                torch=str(torch.__version__),
                hip=torch.version.hip,
                cuda=torch.version.cuda,
                backend=backend,
                persistent_reductions=os.environ.get("TORCHINDUCTOR_PERSISTENT_REDUCTIONS", "1") == "1",
                compiler_options=getattr(agent, "_ufo_compiler_options", {}),
            ),
        )
        _write(args.output / "contract.json", contract)
        steps = updates = 0
        z = None
        elapsed_prefix = 0.0
        last_save = 0
        last_eval = 0
        continuation_start = None
        transition_receipt = None
        if args.continue_from is not None:
            restored = continue_checkpoint(
                args.continue_from, agent, replay, expert, contract, parent_sha256=args.parent_sha256
            )
            steps, updates = restored["steps"], restored["updates"]
            continuation_start = steps
            elapsed_prefix = float(restored["extra"].get("training_elapsed_seconds", 0.0))
            last_eval = steps
            transition_receipt = restored["transition"]
            _write(args.output / "data-transition.json", restored["transition"])
            env.reset()
        elif args.resume:
            restored = load_checkpoint(checkpoint, agent, replay, expert, contract)
            env.load_state_dict(restored["extra"]["environment"])
            context = restored["extra"]["z"]
            z = None if context is None else context.to("cuda:0")
            steps, updates = restored["steps"], restored["updates"]
            elapsed_prefix = float(restored["extra"].get("training_elapsed_seconds", 0.0))
            if not np.isfinite(elapsed_prefix) or elapsed_prefix < 0:
                raise ValueError("Invalid checkpoint training duration")
            last_save = steps
            last_eval = int(restored["extra"].get("last_eval", 0))
            transition_receipt = restored["extra"].get("data_transition")
        else:
            env.reset()
        if args.qualify_evaluation:
            evidence = evaluate_training_motions(agent, env, expert, motion_limit=2)
            _write(args.output / "evaluation-qualification.json", evidence)
            env.reset()
            z = None
        counts = {
            name: sum(p.numel() for p in getattr(agent._model, name).parameters())
            for name in (
                "_actor",
                "_forward_map",
                "_backward_map",
                "_critic",
                "_discriminator",
                "_aux_critic",
            )
        }
        _write(
            args.output / "architecture.json",
            dict(
                parameters=counts,
                trainable=sum(counts.values()),
                replay_bytes=replay.allocated_bytes,
                replay_shards=[
                    dict(
                        device=str(s["device"]),
                        world_columns=s["count"],
                        bytes=sum(
                            v.numel() * v.element_size()
                            for v in [
                                *s["storage"].values(),
                                *s["ends"].values(),
                                s["episodes"],
                                s["current_episode"],
                            ]
                        ),
                    )
                    for s in replay.shards
                ],
                expert_frames=int(expert.lengths.sum()),
                expert_windows=len(expert.identity),
                history_reconstructed=True,
                width=args.width,
                layers=args.layers,
                amp=args.amp,
                compiler_options=getattr(agent, "_ufo_compiler_options", {}),
                native_geometry=565,
                njmax=16384,
                physics_dt=0.002,
                substeps=10,
                cpu_dynamics=False,
            ),
        )

        def save():
            finite_model(agent)
            save_checkpoint(
                checkpoint,
                agent,
                replay,
                expert,
                contract,
                steps=steps,
                updates=updates,
                extra=dict(
                    environment=env.state_dict(),
                    z=z,
                    training_elapsed_seconds=elapsed_prefix + time.monotonic() - start,
                    last_eval=last_eval,
                    data_transition=transition_receipt,
                ),
            )
            with checkpoint.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            _write(
                args.output / "checkpoint.json",
                dict(
                    steps=steps,
                    updates=updates,
                    sha256=digest,
                    complete_replay=True,
                    complete_optimizers=True,
                    physics=True,
                    rng=True,
                ),
            )

        start = time.monotonic()
        last_save_time = start
        torch.cuda.reset_peak_memory_stats()
        while (
            training_pending(
                steps,
                args.steps,
                elapsed_prefix + time.monotonic() - start,
                args.minimum_training_seconds,
                args.until_stopped,
            )
            and not stopped
        ):
            begin = time.monotonic()
            obs = env.observation
            with torch.no_grad():
                z = agent.maybe_update_rollout_context(z, env.ticks[:, None], buffers)
                action = agent._model.act(obs, z, mean=False)
            new, reward, terminated, truncated, info = env.step(action)
            replay.extend(
                dict(
                    observation=obs,
                    action=action.float(),
                    z=z.float(),
                    next=dict(
                        observation=info["next_observation"], terminated=terminated, truncated=truncated
                    ),
                    aux_rewards=info["aux_rewards"],
                )
            )
            steps += args.num_envs
            metrics = {}
            collect_seconds = time.monotonic() - begin
            learner_begin = time.monotonic()
            if len(replay) >= max(args.seed_steps, args.num_envs):
                for _ in range(args.updates_per_tick):
                    metrics = agent.update(buffers, steps)
                    finite = torch.stack([torch.isfinite(v).all() for v in metrics.values()])
                    if not bool(finite.all()):
                        raise FloatingPointError("Nonfinite UFO learner metric")
                    updates += 1
            learner_seconds = time.monotonic() - learner_begin
            if steps - last_eval >= args.eval_every:
                try:
                    evaluated = evaluate_training_motions(agent, env, expert, should_stop=lambda: stopped)
                except InterruptedError:
                    if not stopped:
                        raise
                    env.reset()
                    z = None
                    save()
                    last_save = steps
                    break
                evaluated["steps"] = steps
                _write(args.output / "evaluation.json", evaluated)
                with (args.output / "evaluations.jsonl").open("a") as stream:
                    stream.write(json.dumps(evaluated, allow_nan=False) + "\n")
                env.reset()
                z = None
                last_eval = steps
                print(
                    json.dumps(
                        dict(
                            steps=steps,
                            tracking_emd=evaluated["tracking_emd"],
                            evaluation_motions=evaluated["motions"],
                        )
                    ),
                    flush=True,
                )
            row = dict(
                steps=steps,
                updates=updates,
                replay_transitions=len(replay),
                elapsed_seconds=elapsed_prefix + time.monotonic() - start,
                collection_seconds=collect_seconds,
                learner_seconds=learner_seconds,
                metrics={k: float(v.float().mean()) for k, v in metrics.items()},
                fallen_fraction=float(info["fallen"].float().mean()),
                mean_self_contact=float(info["self_contact_fraction"].mean()),
                mean_undesired_contact=float(info["aux_rewards"]["penalty_undesired_contact"].mean()),
                mean_raw_aux_reward=float(reward.mean()),
                torch_peak_vram_bytes=torch.cuda.max_memory_allocated(),
                torch_reserved_vram_bytes=torch.cuda.memory_reserved(),
                tracking_emd=evaluated["tracking_emd"] if last_eval == steps else None,
                torch_vram_by_device=[
                    dict(
                        device=i,
                        allocated=torch.cuda.memory_allocated(i),
                        reserved=torch.cuda.memory_reserved(i),
                        peak=torch.cuda.max_memory_allocated(i),
                    )
                    for i in range(torch.cuda.device_count())
                ],
            )
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            if checkpoint_due(
                steps,
                updates,
                last_save,
                time.monotonic() - last_save_time,
                checkpoint_every=args.checkpoint_every,
                checkpoint_seconds=args.checkpoint_seconds,
            ) or (continuation_start is not None and steps - continuation_start >= 20480):
                save()
                last_save = steps
                last_save_time = time.monotonic()
                continuation_start = None
            if steps // args.num_envs % 10 == 0:
                print(json.dumps(row), flush=True)
        if z is not None and steps != last_save:
            save()
        _write(
            args.output / "result.json",
            dict(
                steps=steps,
                updates=updates,
                stop_requested=stopped,
                budget_reached=steps >= args.steps,
                minimum_duration_reached=elapsed_prefix + time.monotonic() - start
                >= args.minimum_training_seconds,
                elapsed_seconds=elapsed_prefix + time.monotonic() - start,
                qualification_only=args.qualify_runtime,
                backend=backend,
            ),
        )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
