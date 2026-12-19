"""Read frozen restoration goals and check them against the current task metadata."""

import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads(
    Path(__file__).with_name("protocol.json").read_text(encoding="utf-8")
)


DROID_MODELS = {
    "groot_n17_droid": (
        "nvidia/GR00T-N1.7-DROID",
        "113eb584e6b4a0c3214483c53bce132cd0ddf5e7",
    ),
    "flux3_droid_fp8r": (
        "black-forest-labs/flux-3-action-droid/variants/fp8r",
        "7305ef6d95de95ca4100c2e117c23ce580307335",
    ),
}
if os.environ.get("SIDEFIX_SUITE") == "droid-600":
    PROTOCOL = dict(
        PROTOCOL,
        policies={
            "groot_n17_droid": "GR00T-N1.7-DROID",
            "flux3_droid_fp8r": "FLUX 3 Action DROID FP8r",
        },
    )


@dataclass(frozen=True)
class Scene:
    task_id: str
    instruction: str
    target: str
    # Maps from runner state roles to USD names. Anchors never earn points.
    protected: dict[str, str]
    anchors: dict[str, str]
    mode: str
    checks: dict[str, list[str]]
    source: str = "环境监督器操作"


def validate(scene: Scene):
    task = scene.task_id
    folder = ROOT / "scene_tasks" / task
    usd = ROOT / "my_scenes" / task / f"{task}.usda"
    match = re.search(
        r'string targetPrim\s*=\s*"/world/([^"]+)"', usd.read_text(encoding="utf-8")
    )
    if match and match[1] != scene.target:
        raise ValueError(f"{task}: USD target {match[1]} differs from {scene.target}")
    if scene.mode not in {
        "pose",
        "fallen",
        "fruit",
        "stack",
        "lid",
        "table_xy",
        "placement",
    }:
        raise ValueError(f"{task}: unknown mode")
    if (
        not scene.protected
        or not scene.instruction
        or not set(scene.checks) <= set(scene.protected.values())
    ):
        raise ValueError(f"{task}: invalid restoration scope")
    names = [scene.target, *scene.protected.values(), *scene.anchors.values()]
    if len(set(names)) != len(names) or scene.protected.keys() & scene.anchors.keys():
        raise ValueError(f"{task}: duplicate object or role")
    # Parse literal contact lists only, without importing Isaac Lab or running the task.
    source = folder / "task" / (task.split("-", 2)[2] + "Task.py")
    nodes = ast.walk(ast.parse(source.read_text(encoding="utf-8")))
    contacts = next(
        ast.literal_eval(n.value)
        for n in nodes
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", None) == "contact_object_list"
    )
    if set(contacts) - {"table", "tray", "plate_large"} != set(names):
        raise ValueError(f"{task}: goal and task objects differ")


def catalog() -> dict[str, Scene]:
    goals = json.loads(
        Path(__file__).with_name("goals.json").read_text(encoding="utf-8")
    )
    scenes = {task: Scene(task, **spec) for task, spec in goals.items()}
    current = {p.name for p in (ROOT / "my_scenes").glob("[NI]0?-??-*")}
    if current != scenes.keys():
        raise ValueError(f"Stale scene list: {current.symmetric_difference(scenes)}")
    for scene in scenes.values():
        validate(scene)
    return scenes


def plan(scenes):
    for policy in PROTOCOL["policies"]:
        for task in scenes:
            for seed in PROTOCOL["seeds"]:
                yield {"policy": policy, "task_id": task, "seed": seed}
