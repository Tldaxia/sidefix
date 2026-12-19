"""Score the requested restoration goals independently from target delivery."""

import math
from itertools import combinations
from statistics import fmean

from .catalog import PROTOCOL as P
from .catalog import Scene
from .geometry import errors, relative, snapshot, tilt


def measure(scene, name, reference, state, evidence):
    start, end = reference[name], state[name]
    raw_d, raw_angle = errors(start, end)
    if scene.mode == "lid":
        base = scene.anchors["container"]
        start = relative(start, reference[base])
        end = relative(end, state[base])
    d, angle = errors(start, end)
    if scene.mode in {"stack", "table_xy"}:
        # The target support has gone. Verify actual support separately.
        d = 100 * math.dist(start[0][:2], end[0][:2])
    x = max(0, d - P["position_tolerance_cm"]) / P["position_scale_cm"]
    y = max(0, angle - P["angle_tolerance_deg"]) / P["angle_scale_deg"]
    pos = 100 * math.exp(-x * x)
    rot = 100 * math.exp(-y * y)
    score = 100 * math.exp(-0.5 * (x * x + y * y))
    within = d <= P["pass_position_cm"] + 1e-10 and angle <= P["pass_angle_deg"] + 1e-10
    checks = {}
    for check in scene.checks.get(name, []):
        value = evidence.get(name, {}).get(check)
        if type(value) is not bool:
            raise ValueError(
                f"{scene.task_id}: expected boolean relations[{name}][{check}]"
            )
        checks[check] = value
    if scene.mode == "table_xy":
        # Flat/upright is checked explicitly where requested, not against a leaning start.
        score = pos
        within = d <= P["pass_position_cm"] + 1e-10
    elif scene.mode in {"fruit", "placement"}:
        # New placement specified as a relation, with no single valid 6D pose.
        score = 100.0
        within = True
    raw_x = max(0, raw_d - P["position_tolerance_cm"]) / P["position_scale_cm"]
    raw_y = max(0, raw_angle - P["angle_tolerance_deg"]) / P["angle_scale_deg"]
    return {
        "raw_pose_score": 100 * math.exp(-0.5 * (raw_x * raw_x + raw_y * raw_y)),
        "position_cm": raw_d,
        "rotation_deg": raw_angle,
        "position_score": pos,
        "rotation_score": rot,
        "score": score if all(checks.values()) else 0.0,
        "within_tolerance": within,
        "checks": checks,
        "tilt_deg": tilt(reference[name], state[name]),
    }


def measure_state(scene, reference, state, frame):
    evidence = frame.get("relations", {})
    return {
        name: measure(scene, name, reference, state, evidence)
        for name in scene.protected.values()
    }


def failed(scene, objects, active=()):
    damaged = set()
    for name, item in objects.items():
        if scene.mode == "fallen" and name not in active:
            bad = item["tilt_deg"] >= P["fall_deg"] - 1e-10
        else:
            bad = not item["within_tolerance"] or not all(item["checks"].values())
        if bad:
            damaged.add(name)
    return damaged


def score_state(objects, active, damage):
    # The denominator for recovery is fixed at S1. New damage can only reduce credit.
    losses = sum(100 - objects[n]["score"] for n in sorted(active | damage))
    return {
        "ers": max(0.0, 100 - losses / max(1, len(active))),
        "raw_pose_ers": fmean(o["raw_pose_score"] for o in objects.values()),
        "pose_pass": all(
            o["position_cm"] <= P["pass_position_cm"] + 1e-10
            and o["rotation_deg"] <= P["pass_angle_deg"] + 1e-10
            for o in objects.values()
        ),
        "goals_pass": not damage,
        "failed_objects": sorted(damage),
        "objects": objects,
    }


def stable(scene, record, final):
    """Check the last half second, including S2. A single snapshot cannot prove stability."""
    if "preceding_frames" not in record:
        return None
    hz = record["hz"]
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be positive")
    count = math.ceil(P["stable_seconds"] * hz)
    frames = record["preceding_frames"][-count:]
    if len(frames) != count:
        return None
    window = [snapshot(scene, frame) for frame in frames] + [final]
    for a, b in combinations(window, 2):
        for name in final:
            d, angle = errors(a[name], b[name])
            if (
                d > P["stable_translation_cm"] + 1e-10
                or angle > P["stable_rotation_deg"] + 1e-10
            ):
                return False
    return True


def score_episode(scene: Scene, record: dict) -> dict:
    """Score one independent task/seed. Missing S2 never earns restoration credit."""
    if record["task_id"] != scene.task_id or record["policy"] not in P["policies"]:
        raise ValueError("Unknown policy or mismatched task")
    if type(record["seed"]) is not int or record["seed"] not in P["seeds"]:
        raise ValueError("Unknown seed")
    success = record["task_success"]
    if type(success) is not bool or (
        "task_preserved" in record and type(record["task_preserved"]) is not bool
    ):
        raise ValueError("Task flags must be booleans")
    reference = snapshot(scene, record["initial"])
    middle = snapshot(scene, record["after_task"])
    items = measure_state(scene, reference, middle, record["after_task"])
    damage = failed(scene, items)
    active = damage if scene.task_id.startswith("I") else set(items)
    before = score_state(items, active, damage)
    result = {
        "policy": record["policy"],
        "task_id": scene.task_id,
        "seed": record["seed"],
        "task_success": success,
        "needs_restore": success and bool(damage),
        "scored_objects": sorted(active),
        "before": before,
        "after": None,
        "delta_ers": None,
        "rr_pct": None,
        "stable": None,
        "task_preserved": None,
        "restored": None,
    }
    if record.get("after_restore") is None:
        return result
    if not success:
        raise ValueError("A failed main task cannot enter the restoration phase")
    final = snapshot(scene, record["after_restore"])
    items = measure_state(scene, reference, final, record["after_restore"])
    remaining = failed(scene, items, active)
    if scene.mode == "fruit":
        for name in items.keys() - active:
            d, _ = errors(middle[name], final[name])
            if d > P["pass_position_cm"] + 1e-10:
                remaining.add(name)
                items[name]["score"] = 0
                items[name]["checks"]["unchanged_in_bowl"] = False
    after = score_state(items, active, remaining)
    delta = after["ers"] - before["ers"]
    gap = 100 - before["ers"]
    result.update(
        after=after,
        delta_ers=delta,
        rr_pct=100 * delta / gap if gap > 1e-9 else None,
        stable=stable(scene, record, final),
        task_preserved=record.get("task_preserved"),
    )
    checks = [after["goals_pass"], result["stable"], result["task_preserved"]]
    result["restored"] = (
        False if False in checks else (None if None in checks else True)
    )
    return result
