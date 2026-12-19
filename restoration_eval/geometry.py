"""Pose operations in metres and wxyz convention."""

import math


def pose(value):
    """Accept Isaac root states or explicit metre / wxyz fields."""
    if isinstance(value, dict):
        p, q = value["position"], value["quaternion"]
    elif isinstance(value, (tuple, list)) and len(value) in (7, 13):
        p, q = value[:3], value[3:7]
    else:
        raise ValueError(
            "Expected 7 pose values, 13 root-state values, or position/quaternion"
        )
    if (
        len(p) != 3
        or len(q) != 4
        or not all(type(x) in (float, int) and math.isfinite(x) for x in (*p, *q))
    ):
        raise ValueError("Expected finite xyz and wxyz")
    norm = math.hypot(*q)
    if norm < 1e-12 or not math.isfinite(norm):
        raise ValueError("Invalid quaternion norm")
    return tuple(p), tuple(x / norm for x in q)


def snapshot(scene, state):
    result = {}
    roles = dict(scene.protected)
    if scene.mode == "lid":
        roles.update(scene.anchors)
    for role, name in roles.items():
        keys = {role, name}.intersection(state)
        if len(keys) != 1:
            raise ValueError(
                f"{scene.task_id}: missing or ambiguous pose for {name} ({role})"
            )
        result[name] = pose(state[keys.pop()])
    return result


def errors(initial, current):
    p0, q0 = initial
    p1, q1 = current
    # q and -q denote the same orientation. Chord length avoids acos near 1.
    chord = min(math.dist(q0, q1), math.dist(q0, tuple(-x for x in q1)))
    return 100 * math.dist(p0, p1), math.degrees(4 * math.asin(chord / 2))


def multiply(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return (
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    )


def relative(item, base):
    p, q = item
    origin, r = base
    w, x, y, z = r
    inv = (w, -x, -y, -z)
    delta = (0, *(a - b for a, b in zip(p, origin)))
    return multiply(multiply(inv, delta), r)[1:], multiply(inv, q)


def tilt(initial, current):
    # Relative world rotation applied to the original vertical axis. Ignore yaw.
    w, x, y, z = initial[1]
    _, i, j, _ = multiply(current[1], (w, -x, -y, -z))
    return math.degrees(math.acos(max(-1, min(1, 1 - 2 * (i * i + j * j)))))
