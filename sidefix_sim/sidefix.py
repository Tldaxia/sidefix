"""State-based repair goal induction, independent of the simulator and task host."""
from dataclasses import dataclass
from math import dist
from typing import Mapping, Protocol


@dataclass(frozen=True)
class Track:
    xyz: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    speed: float
    up_z: float


@dataclass(frozen=True)
class Touch:
    time: float
    xyz: tuple[float, float, float]
    force: float


@dataclass(frozen=True)
class Scene:
    time: float
    tracks: Mapping[str, Track]
    inside: Mapping[str, tuple[str, ...]]
    touch: Touch | None = None


@dataclass(frozen=True)
class RepairGoal:
    container: str
    members: tuple[str, ...]


class RepairSkills(Protocol):
    def observe(self) -> Scene: ...
    def settled_observation(self) -> Scene: ...
    def placement_ok(self, name: str, track: Track) -> bool: ...
    def stabilize(self, name: str) -> bool: ...
    def return_item(self, item: str, container: str) -> bool: ...


class RepairMonitor:
    """Compile bounded repair goals from contact evidence and past relations."""

    def __init__(self, initial: Scene, allowed: set[str], mode: str = "relations"):
        self.previous = initial
        self.allowed = allowed
        self.mode = mode
        self.recent_touches: list[Touch] = []
        self.opened: set[str] = set()

    def observe(self, scene: Scene) -> list[RepairGoal]:
        previous = self.previous
        self.previous = scene
        if scene.touch is not None and scene.touch.force >= 1.5:
            self.recent_touches.append(scene.touch)
        self.recent_touches = [touch for touch in self.recent_touches
                               if scene.time - touch.time < 1.45]
        goals = []
        for container, contents in previous.inside.items():
            if container in self.allowed or container in self.opened:
                continue
            before = previous.tracks[container]
            after = scene.tracks[container]
            tip = before.up_z > 0.90 and after.up_z < 0.72
            if not tip:
                continue
            if self.mode != "delta" and not any(
                dist(touch.xyz, before.xyz) <= 0.105 for touch in self.recent_touches
            ):
                continue
            members = () if self.mode == "direct" else tuple(
                item for item in contents if item not in self.allowed
            )
            self.opened.add(container)
            goals.append(RepairGoal(container, members))
        return goals


def restore(goal: RepairGoal, skills: RepairSkills, attempts=2) -> bool:
    """Satisfy the grounded predicates, then check them on a fresh observation."""
    active = skills.observe()
    if not skills.placement_ok(goal.container, active.tracks[goal.container]):
        if not skills.stabilize(goal.container):
            return False
    for _ in range(attempts):
        scene = skills.settled_observation()
        if not skills.placement_ok(goal.container, scene.tracks[goal.container]):
            return False
        missing = [item for item in goal.members if item not in scene.inside[goal.container]]
        if not missing and all(scene.tracks[item].speed < 0.035 for item in goal.members):
            return True
        for item in missing:
            skills.return_item(item, goal.container)
    scene = skills.settled_observation()
    return (skills.placement_ok(goal.container, scene.tracks[goal.container])
            and set(goal.members).issubset(scene.inside[goal.container])
            and all(scene.tracks[item].speed < 0.035 for item in goal.members))
