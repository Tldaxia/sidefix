"""Physical predicates shared by the live bridge and offline tests."""

import math
from itertools import combinations, product

import numpy as np

from .catalog import PROTOCOL
from .geometry import errors, pose, relative, tilt

COS = math.cos(math.radians(PROTOCOL["pass_angle_deg"]))
EPS = PROTOCOL["pass_position_cm"] / 100


def rotation(state):
    w, x, y, z = pose(state)[1]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def supported(force):
    return math.hypot(*force) >= 0.1 and force[2] >= math.hypot(*force[:2])


def relations(scene, initial, frame, force, box):
    """force(a,b) in N, box(a) = eight world-space corners, both at this frame."""

    def on(a, b):
        return supported(force(a, b))

    def axis(a, longest):
        R = rotation(frame[a])
        span = np.ptp(np.asarray(box(a)) @ R, axis=0)
        return R[:, np.argmax(span) if longest else np.argmin(span)]

    def check(a, key):
        op, _, b = key.partition(":")
        p = np.array(frame[a][:3])
        start = np.array(initial[scene.target][:3])
        R = rotation(frame[a])
        if op == "on":
            return on(a, b)
        if op == "on_table":
            return on(a, "table")
        if op == "covers":
            ref = relative(pose(initial[a]), pose(initial[b]))
            now = relative(pose(frame[a]), pose(frame[b]))
            d, angle = errors(ref, now)
            return on(a, b) and d <= 100 * EPS and angle <= PROTOCOL["pass_angle_deg"]
        if op == "base_unchanged":
            d, angle = errors(pose(initial[b]), pose(frame[b]))
            return d <= 100 * EPS and angle <= PROTOCOL["pass_angle_deg"]
        if op == "long_edges_parallel":
            return abs(axis(a, True) @ axis(b, True)) >= COS
        if op == "flat":
            return abs(axis(a, False)[2]) >= COS
        if op == "upright":
            return tilt(pose(initial[a]), pose(frame[a])) <= PROTOCOL["pass_angle_deg"]
        if op == "buttons_up":
            return R[2, 2] > 0
        if op == "buttons_up_flat":
            return R[2, 2] >= COS
        if op == "at_target_start":
            return math.dist(p[:2], start[:2]) <= EPS
        # The camera-facing axes differ across the N03 layouts.
        if op == "left_of_target_start":
            return p[1] > start[1]
        if op == "right_of_target_start":
            return p[1] < start[1]
        if op == "front_of_target_start":
            return p[0] < start[0]
        if op == "behind_target_start":
            return p[0] > start[0]
        if op == "behind":
            return p[0] > frame[b][0]
        if op == "tail_on_right_edge":
            tail = np.asarray(box(a))
            x = tail @ R[:, 0]
            end = tail[x < x.mean()].mean(axis=0)
            block = np.asarray(box(b))
            return (
                on(a, b)
                and abs(end[0] - block[:, 0].max()) <= EPS
                and abs(end[1] - block[:, 1].mean()) <= EPS
                and R[0, 0] > 0
            )
        if op == "emitter_on_table_right":
            return R[0, 0] > 0 and R[2, 0] < 0 and p[0] > start[0] and on(a, "table")
        if op == "inverted_over":
            cup = np.asarray(box(a))
            block = np.asarray(box(b))
            return (
                tilt(pose(initial[a]), pose(frame[a])) <= 10
                and on(a, "table")
                and np.all(block.min(axis=0) >= cup.min(axis=0) - 0.005)
                and np.all(block.max(axis=0) <= cup.max(axis=0) + 0.005)
            )
        if op == "inside":
            # Fruit centers may sit above the rim in the initial mound.
            bowl = np.asarray(box(b))
            origin = np.asarray(frame[b][:3])
            rb = rotation(frame[b])
            corners = (bowl - origin) @ rb
            half = np.ptp(corners, axis=0) / 2
            point = (p - origin) @ rb - corners.mean(axis=0)
            return (
                math.hypot(*point[:2]) <= min(half[:2])
                and -half[2] <= point[2] <= half[2] + 0.1
                and not on(a, "table")
                and math.hypot(*force(a, "gripper")) < 0.1
            )
        raise ValueError(key)

    return {
        name: {key: bool(check(name, key)) for key in keys}
        for name, keys in scene.checks.items()
    }


class Delivery:
    """Main-task predicate. Keep monitoring the current window during phase two."""

    def __init__(self, scene, folder):
        self.scene = scene
        self.family = scene.task_id[:3]
        self.window = []
        if self.family == "N03":
            self.points = np.load(folder / "vertices.npy", allow_pickle=False)
        elif self.family == "I02":
            import ast

            nodes = ast.parse((folder / "settings.py").read_text()).body
            bounds = next(
                ast.literal_eval(n.value)
                for n in nodes
                if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "BOUNDS"
            )
            self.points = np.array(list(product(*zip(*bounds))))

    @property
    def destination(self):
        return {"N02": "table", "N03": "tray", "I02": "tray"}.get(
            self.family, "plate_large"
        )

    def update(self, frame, force, grip):
        a, b = self.scene.target, self.destination
        good = supported(force(a, b))
        if self.family == "N02":
            return bool(good)
        t, p = frame[a], frame[b]
        if self.family in {"I02", "N03"}:
            points = (
                self.points @ rotation(t).T + np.subtract(t[:3], p[:3])
            ) @ rotation(p)
            good = good and np.linalg.norm(points[:, :2], axis=1).max() <= (
                0.115 if self.family == "I02" else 0.16541
            )
        else:
            good = good and math.dist(t[:2], p[:2]) <= 0.16541
        if self.family == "I02":
            good = good and grip < 0.1 and math.hypot(*force(a, "gripper")) < 0.1
        count = 6 if self.family == "I02" else 15
        self.window = (self.window + [pose(t)])[-count:] if good else []
        if len(self.window) < count:
            return False
        return self.family != "I02" or all(
            d <= 0.2 and angle <= 2
            for d, angle in (errors(x, y) for x, y in combinations(self.window, 2))
        )
