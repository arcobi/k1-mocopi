"""Contact-confirmed falls, without killing a low or tilted recovery attempt.

The K1 can land on its head and arms while its trunk remains above the floor.
Head, shoulder and trunk collision bodies therefore end this flat-ground task.
Foot, knee and hand contact alone are not fall evidence. This rule deliberately
does not classify every limb-supported collapse or change reference admission.
"""

SHOULDER_BODIES = (
    "aaleft_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "aaright_shoulder_pitch_link",
    "right_shoulder_roll_link",
)

HEAD_BODIES = ("aahead_yaw_link", "aahead_pitch_link")
FALL_CONTRACT = {
    "version": "k1-head-shoulder-torso-ground-contact-v2",
    "bodies": ["trunk", *HEAD_BODIES, *SHOULDER_BODIES],
    "event": "any head, shoulder or trunk collision geometry touches the ground plane",
    "sampling": "every physics substep; latched across the control interval",
    "height_or_tilt_termination": False,
    "reference_admission_changed": False,
}


def fall_contact_flags(model, data):
    """Return separate trunk/head/shoulder flags; positive-distance contacts do not count."""
    trunk = model.body("trunk").id
    heads = tuple(model.body(name).id for name in HEAD_BODIES)
    shoulders = tuple(model.body(name).id for name in SHOULDER_BODIES)
    ground = model.geom("ground").id
    torso_contact = head_contact = shoulder_contact = False
    for contact in data.contact[: data.ncon]:
        if contact.dist > 0:
            continue
        if contact.geom1 == ground:
            body = model.geom_bodyid[contact.geom2]
        elif contact.geom2 == ground:
            body = model.geom_bodyid[contact.geom1]
        else:
            continue
        torso_contact |= body == trunk
        head_contact |= body in heads
        shoulder_contact |= body in shoulders
    return bool(torso_contact), bool(head_contact), bool(shoulder_contact)


def torso_ground_contact(model, data):
    return fall_contact_flags(model, data)[0]


def head_ground_contact(model, data):
    return fall_contact_flags(model, data)[1]


def shoulder_ground_contact(model, data):
    return fall_contact_flags(model, data)[2]


def critical_body_ground_contact(model, data):
    return any(fall_contact_flags(model, data))


def fall_reason(torso_contact, head_contact, shoulder_contact=False):
    if torso_contact:
        return "torso_ground_contact"
    if head_contact:
        return "head_ground_contact"
    if shoulder_contact:
        return "shoulder_ground_contact"
    return None
