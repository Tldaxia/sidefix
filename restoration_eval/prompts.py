from .catalog import ROOT


def task_dir(scene):
    return ROOT / "scene_tasks" / scene.task_id


def task_name(scene):
    return scene.task_id.split("-", 2)[2] + "Task"


def prompts(scene):
    """Load the local prompt implementation only when instructions are needed."""
    from ._private_prompts import prompts as generate

    return generate(scene)
