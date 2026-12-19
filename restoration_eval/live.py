"""Explicit single-trial entry point for the project's Isaac container."""

import argparse
import json
from pathlib import Path

from .catalog import DROID_MODELS, PROTOCOL, ROOT, catalog
from .prompts import prompts, task_dir, task_name


def run(args, scene):
    import omni.client
    from robolab import constants
    from robolab.core.environments.config import parse_env_cfg
    from robolab.core.environments.runtime import create_env
    from robolab.core.world.world_state import get_world
    from robolab.registrations.droid.auto_env_registrations_jointpos import (
        auto_register_droid_envs,
    )
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

    from .bridge import IsaacBridge, collect, connect

    omni.client.set_retries(0, 0, 0)
    constants.set_output_dir(str(args.out.resolve()))
    constants.ENABLE_SUBTASK_PROGRESS_CHECKING = False
    constants.RECORD_IMAGE_DATA = False
    task = task_name(scene)
    cameras = (
        WRIST_LEFT_RIGHT
        if args.policy in ("cosmos3_nano", "flux3_droid_fp8r")
        else None
    )
    auto_register_droid_envs(
        task_dirs=[str(task_dir(scene) / "task")], task=[task], cameras=cameras
    )
    cfg = parse_env_cfg(task, seed=args.seed, num_envs=1, device="cuda:0")
    robot = (
        ROOT / "benchmarks/.runtime/my-scenes-photos.f3WAs5/robot-materials/franka.usd"
    )
    if robot.is_file():
        cfg.scene.robot.spawn.usd_path = str(robot)
    cfg.recorders = None
    cfg.observations.viewport_cam = None
    cfg.scene.egocentric_mirrored_camera = None
    cfg.episode_length_s = 190
    cfg.instruction = prompts(scene)[0]
    for sensor in vars(cfg.scene).values():
        if hasattr(sensor, "filter_prim_paths_expr") and hasattr(
            sensor, "history_length"
        ):
            sensor.history_length = 0
    env, _ = create_env(cfg)
    try:

        def factory(policy, seed, phase):
            return connect(
                policy, args.host, args.port, seed, f"{scene.task_id}-{seed}-{phase}"
            )

        record, result = collect(
            IsaacBridge(env, get_world(env), scene),
            scene,
            args.policy,
            args.seed,
            factory,
        )
        if args.policy in DROID_MODELS:
            record["configured_checkpoint"], record["revision"] = DROID_MODELS[
                args.policy
            ]
        if args.policy == "groot_n17":
            record["configured_checkpoint"] = "nvidia/GR00T-N1.7-DROID"
            result["configured_checkpoint"] = record["configured_checkpoint"]
        for filename, data in (("episode.jsonl", record), ("score.json", result)):
            with (args.out / filename).open("x", encoding="utf-8") as f:
                print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=PROTOCOL["policies"], required=True)
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"], required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scene = catalog()[args.task]
    from isaaclab.app import AppLauncher

    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    try:
        run(args, scene)
    finally:
        app.close()


if __name__ == "__main__":
    main()
