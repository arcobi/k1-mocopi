"""Allow a source-bound dataset repair while preserving learner and physics."""

import copy

MUTABLE_SOURCES = {
    "ufo_agent.py",
    "ufo_env.py",
    "ufo_replay.py",
    "ufo_train.py",
    "ufo_evaluation.py",
    "ufo_data_transition.py",
    "ufo_reset.py",
}


def validate_transition(old, new):
    if new.get("expert_sampling") != "uniform_reference_window_v1":
        raise ValueError("Corrected references require uniform admitted windows")
    from .ufo_reset import RESET_GEOMETRY_CONTRACT

    if new["environment"]["reset"].get("geometry") != RESET_GEOMETRY_CONTRACT:
        raise ValueError("Corrected references require exact native reset geometry")
    a, b = copy.deepcopy(old), copy.deepcopy(new)
    for value in (a, b):
        for key in ("expert_source_policy", "expert_source_weights", "expert_sampling"):
            value.pop(key, None)
        env = value["environment"]
        for key in ("reference_manifest", "reference_admission"):
            env.pop(key)
        env["reset"].pop("sampler")
        geometry = env["reset"].pop("geometry", None)
        if geometry is not None and geometry != RESET_GEOMETRY_CONTRACT:
            raise ValueError("Unknown reference reset geometry contract")
        for key in MUTABLE_SOURCES:
            value["sources"].pop(key, None)
    if a != b:
        raise ValueError("Dataset transition changed physics, learner, rewards or unrelated sources")
    if new["environment"]["reference_manifest"] == old["environment"]["reference_manifest"]:
        raise ValueError("Dataset transition requires a corrected reference manifest")
