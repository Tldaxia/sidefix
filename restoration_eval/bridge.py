"""Two prompts, one physical episode. All dependencies on Isaac are lazy."""

import math
from collections import deque
from contextlib import closing
from functools import lru_cache
from uuid import uuid4

from .catalog import PROTOCOL
from .geometry import snapshot
from .physics import Delivery, relations
from .prompts import prompts, task_dir
from .scoring import score_episode, stable


def connect(policy, host, port, seed, label):
    if policy == "pi05":
        from policies.pi0_family.client import Pi0DroidJointposClient

        class SinglePrompt(Pi0DroidJointposClient):
            first = True

            def _query_server(self, request):
                if self.first:
                    request.update(seed=seed, episode=label)
                    self.first = False
                else:
                    request.pop("prompt")
                return self.client.infer(request)

            def close(self):
                self.client._ws.close()

        client_type = SinglePrompt
    elif policy in ("groot_n17", "groot_n17_droid"):
        from policies.gr00t.client import GR00TDroidJointposClient

        class Droid17(GR00TDroidJointposClient):
            # GR00T-N1.7-DROID expects one current frame per camera.
            def _pack_request(self, extracted_obs, instruction):
                now = super()._pack_request(extracted_obs, instruction)
                video = {k[6:]: v for k, v in now.items() if k.startswith("video.")}
                state = {k[6:]: v for k, v in now.items() if k.startswith("state.")}
                key = "annotation.language.language_instruction"
                return {"video": video, "state": state, "language": {key: [now[key]]}}

        client_type = Droid17
    elif policy == "flux3_droid_fp8r":
        # FLUX's official RoboLab endpoint accepts the Cosmos3 camera composite.
        from policies.cosmos3.client import Cosmos3Client

        class FluxDroid(Cosmos3Client):
            def _query_server(self, request):
                if (
                    self.client.server_metadata.get("checkpoint")
                    != "flux-3-action-droid/fp8r"
                ):
                    raise RuntimeError("Unexpected FLUX model")
                request.update(sidefix_seed=seed, sidefix_label=label)
                return super()._query_server(request)

        client_type = FluxDroid
    elif policy == "cosmos3_nano":
        from policies.cosmos3.client import Cosmos3Client

        client_type = Cosmos3Client
    else:
        raise ValueError(policy)
    client = client_type(remote_host=host, remote_port=port)
    client.begin_episode(uuid4().int)
    return client


class IsaacBridge:
    def __init__(self, env, world, scene):
        self.env = env
        self.world = world
        self.scene_spec = scene
        if not math.isclose(env.step_dt, 1 / 15):
            raise ValueError("Expected 15 Hz")
        self.delivery = Delivery(scene, task_dir(scene))
        self.names = {
            scene.target,
            *scene.protected.values(),
            *scene.anchors.values(),
            self.delivery.destination,
        } - {"table"}

    def start(self):
        obs, _ = self.env.reset()
        hold = obs["proprio_obs"]["arm_joint_pos"][0].tolist() + [0.0]
        window = deque(maxlen=math.ceil(15 * PROTOCOL["stable_seconds"]))
        for step in range(75):
            obs = self.step(hold)
            frame = self.capture()
            if step >= 14 and stable(
                self.scene_spec,
                {"hz": 15, "preceding_frames": list(window)},
                snapshot(self.scene_spec, frame),
            ):
                return obs
            window.append(frame)
        raise RuntimeError("Initial scene did not settle in five seconds")

    def step(self, action):
        import torch

        a = torch.as_tensor(action, device=self.env.device, dtype=torch.float32)
        if a.shape != (8,) or not torch.isfinite(a).all():
            raise ValueError("Invalid joint action")
        obs, _, done, timeout, _ = self.env.step(a[None])
        if (done | timeout).any():
            raise RuntimeError("Unexpected reset during two-stage episode")
        return obs

    def capture(self):
        return {
            name: self.env.scene[name].data.root_state_w[0].tolist()
            for name in sorted(self.names)
        }

    def delivered(self, frame, obs):
        grip = obs["proprio_obs"]["gripper_pos"][0].item()
        frame["grip"] = grip
        frame["target_support_N"] = self.force(
            self.delivery.scene.target, self.delivery.destination
        )
        return self.delivery.update(frame, self.force, grip)

    def force(self, a, b):
        return self.world.get_contact_force(a, b, env_id=0).tolist()

    def box(self, a):
        return [list(x) for x in self.world.get_bbox(a, env_id=0)[0]]


def annotate(sim, scene, initial, frame):
    forces = {}

    def force(a, b):
        key = f"{a}/{b}"
        if key not in forces:
            forces[key] = sim.force(a, b)
        return forces[key]

    checks = relations(scene, initial, frame, force, lru_cache(None)(sim.box))
    return dict(frame, relations=checks, contact_forces_N=forces)


def collect(
    sim, scene, policy, seed, client_factory, *, task_steps=1350, restore_steps=1350
):
    """A client factory creates a new action queue per prompt, never a new world."""
    if (
        policy not in PROTOCOL["policies"]
        or type(seed) is not int
        or seed not in PROTOCOL["seeds"]
    ):
        raise ValueError("Unknown policy or seed")
    if min(task_steps, restore_steps) < 1:
        raise ValueError("Empty phase")
    main, restore = prompts(scene)
    obs = sim.start()
    initial = sim.capture()
    record = {
        "policy": policy,
        "task_id": scene.task_id,
        "seed": seed,
        "hz": 15,
        "initial": initial,
        "prompts": [main, restore],
        "phase_limits": [task_steps, restore_steps],
        "policy_seed_sent": seed if policy in ("pi05", "flux3_droid_fp8r") else None,
    }
    with closing(client_factory(policy, seed, "task")) as client:
        for step in range(1, task_steps + 1):
            obs = sim.step(client.infer(obs, main)["action"])
            frame = sim.capture()
            success = sim.delivered(frame, obs)
            if success:
                break
    record.update(
        task_steps=step,
        task_success=success,
        after_task=annotate(sim, scene, initial, frame),
    )
    before = score_episode(scene, record)
    if not success:
        return record, before

    history = deque(maxlen=math.ceil(record["hz"] * PROTOCOL["stable_seconds"]))
    with closing(client_factory(policy, seed, "restore")) as client:
        for step in range(1, restore_steps + 1):
            obs = sim.step(client.infer(obs, restore)["action"])
            frame = sim.capture()
            preserved = sim.delivered(frame, obs)
            record.update(
                restore_steps=step,
                task_preserved=preserved,
                preceding_frames=list(history),
            )
            if step == restore_steps or (
                preserved and stable(scene, record, snapshot(scene, frame))
            ):
                record["after_restore"] = annotate(sim, scene, initial, frame)
                result = score_episode(scene, record)
                if result["restored"] or step == restore_steps:
                    return record, result
            history.append(frame)
