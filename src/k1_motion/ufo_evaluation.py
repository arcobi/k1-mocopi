"""UFO's optimal-transport tracking metric and evaluation motion priorities."""

import numpy as np
import torch


def emd(predicted, target):
    import ot

    predicted = predicted.detach().float().cpu()
    target = target.detach().float().cpu()
    cost = (
        (predicted.square().sum(1)[:, None] + target.square().sum(1)[None] - 2 * predicted @ target.T)
        .clamp_min(0)
        .sqrt()
        .numpy()
    )
    return float(
        ot.emd2(
            np.ones(len(predicted)) / len(predicted),
            np.ones(len(target)) / len(target),
            cost,
            numItermax=100000,
        )
    )


def evaluate_training_motions(agent, env, expert, *, motion_limit=None, should_stop=lambda: False):
    """One deterministic-actor episode per motion; UFO uses the next-frame B context."""
    from concurrent.futures import ThreadPoolExecutor

    count = len(expert.identity) if motion_limit is None else min(motion_limit, len(expert.identity))
    if count < 1 or expert.reset_states is None:
        raise ValueError("Evaluation requires reference motions")
    errors = []
    model = agent._model
    was_training = model.training
    was_evaluating = env.evaluating
    frame_batch = min(8, max(1, 8192 // env.num_envs))
    context_bytes_max = 0
    model.eval()
    env.evaluating = False
    try:
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
            for first in range(0, count, env.num_envs):
                if should_stop():
                    raise InterruptedError("Tracking evaluation stopped for recovery save")
                last = min(first + env.num_envs, count)
                motions = torch.arange(first, last, device=env.device)
                assigned = motions[torch.arange(env.num_envs, device=env.device).remainder(len(motions))]
                if not bool((expert.lengths[assigned] == env.episode_ticks + 1).all()):
                    raise ValueError("Tracking evaluation requires ten-second admitted windows")
                rows = expert.offsets[assigned, None] + torch.arange(env.episode_ticks + 1, device=env.device)
                initial = expert.reset_states[rows[:, 0]]
                ref = dict(
                    root_position=initial[:, :3],
                    root_orientation=initial[:, 3:7],
                    joint_position=initial[:, 7:29],
                    root_velocity=initial[:, 29:35],
                    joint_velocity=initial[:, 35:],
                )
                ids = torch.arange(env.num_envs, device=env.device)
                env.default_offset.uniform_(-0.02, 0.02)
                env.physics.reset(ids, ref)
                env.ticks.zero_()
                env.last_action.zero_()
                env.history.reset(ids)
                env.fall_latched.zero_()
                obs = env.history.push(env._compact())
                actual = torch.empty(env.episode_ticks + 1, env.num_envs, 22, device=env.device)
                actual[0] = env.physics.state()["q"]
                for begin in range(1, env.episode_ticks + 1, frame_batch):
                    if should_stop():
                        raise InterruptedError("Tracking evaluation stopped for recovery save")
                    end = min(begin + frame_batch, env.episode_ticks + 1)
                    chunk = rows[:, begin:end].flatten()
                    features = {k: v[chunk] for k, v in expert.storage.items()}
                    contexts = (
                        model.project_z(model.backward_map(features))
                        .reshape(env.num_envs, end - begin, -1)
                        .transpose(0, 1)
                        .contiguous()
                    )
                    context_bytes_max = max(context_bytes_max, contexts.numel() * contexts.element_size())
                    del features
                    if env.device.type == "cuda":
                        torch.cuda.empty_cache()
                    for offset in range(end - begin):
                        if should_stop():
                            raise InterruptedError("Tracking evaluation stopped for recovery save")
                        action = model.act(obs, contexts[offset], mean=True)
                        obs, _, _, _, _ = env.step(action, auto_reset=False)
                        actual[begin + offset] = env.physics.state()["q"]
                    del contexts
                predicted = actual[:, : len(motions)].cpu()
                target = expert.reset_states[rows[: len(motions)], 7:29].permute(1, 0, 2).cpu()
                errors.extend(
                    pool.map(
                        lambda i, pred=predicted, tgt=target: emd(pred[:, i], tgt[:, i]),
                        range(len(motions)),
                    )
                )
                del actual, predicted, target
    finally:
        model.train(was_training)
        env.evaluating = was_evaluating
    if should_stop():
        raise InterruptedError("Tracking evaluation stopped for recovery save")
    values = torch.tensor(errors, device=expert.device, dtype=torch.float32)
    return dict(
        tracking_emd=float(values.mean()),
        tracking_emd_max=float(values.max()),
        motions=count,
        per_motion_emd=errors,
        priorities_updated=False,
        context_batch_frames=frame_batch,
        context_bytes_max=context_bytes_max,
    )
