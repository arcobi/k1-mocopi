"""UFO 0b89378's binary net-force penalty, with an explicit K1 body mapping."""

import torch


def contact_contract(body_names, *, original_body_names=None):
    originals = body_names if original_body_names is None else original_body_names
    selected = [name for name in originals if name == "trunk" or "shoulder" in name or "hip" in name]
    if (
        "trunk" not in selected
        or not any("shoulder" in name for name in selected)
        or not any("hip" in name for name in selected)
    ):
        raise ValueError("UFO contact body mapping requires trunk, shoulder and hip bodies")
    indices = []
    for name in selected:
        matches = [i for i, cooked in enumerate(body_names) if cooked == name or cooked.endswith("_" + name)]
        if len(matches) != 1:
            raise ValueError("Ambiguous UFO contact body mapping: " + name)
        indices.extend(matches)
    return dict(
        version="k1-ufo-net-body-contact-v1",
        bodies=[body_names[i] for i in indices],
        original_bodies=selected,
        body_indices=indices,
        upstream_revision="0b89378de02f77712072d983bc43ec2a46455dc0",
        upstream_patterns=["pelvis", "shoulder", "hip"],
        pelvis_mapping="trunk",
        threshold_n=1.0,
        weight=-1.0,
        comparison="any absolute world force component > threshold",
        partners="all contacts including robot self-contact",
        sampling="net force at final physics substep; no interval latch",
    )


def undesired_contact(body_forces, body_indices):
    return torch.any(torch.abs(body_forces[:, body_indices, :]) > 1.0, dim=(1, 2))
