"""Local FP8r adapter for the simulated RoboLab joint-position benchmark."""

import json
import os
import time
from pathlib import Path

import torch
from flux_action.inference.precision import prepare_for_serving
from flux_action.policy import FluxActionPolicy
from flux_action.serving.robolab import RoboLabPolicy, serve

from .catalog import catalog
from .prompts import prompts


class SeededPolicy(RoboLabPolicy):
    @torch.inference_mode()
    def infer(self, obs):
        seed = obs["sidefix_seed"]
        if seed not in (0, 1, 2) or obs["prompt"] not in self.policy._ctx_cache:
            raise ValueError("Unknown seed or prompt")
        start = time.monotonic()
        result = super().infer(obs, seed=seed)
        print(
            "ACTION",
            obs["sidefix_label"],
            self.queries,
            result["action"].shape,
            round(time.monotonic() - start, 3),
        )
        return result


@torch.inference_mode()
def main():
    port = {"1": 19030, "3": 19031}[os.environ["CUDA_VISIBLE_DEVICES"]]
    device = torch.device("cuda:0")
    checkpoint = Path("weights/droid/variants/fp8r")
    print(
        "Loading",
        checkpoint.resolve(),
        json.loads(Path("verified.json").read_text())[
            "variants/fp8r/model.safetensors"
        ],
    )
    policy = FluxActionPolicy.from_pretrained(checkpoint, device="cpu")
    policy.config.validate_inference()
    assert (
        policy.config.quantization == "fp8r"
        and policy.config.chunk_size == 32
        and policy.config.fps == 15
    )
    assert not getattr(policy.text_encoder, "is_mock", False)
    captions = sorted(
        {p for scene in catalog().values() for p in prompts(scene)} | {""}
    )
    assert len(captions) <= 256
    policy.text_encoder.to(device)
    for i, p in enumerate(captions):
        policy._context(p, device)
        if i % 25 == 0:
            print("Encoded", i + 1, len(captions))
    policy.set_text_encoder_offload(True)
    cache = dict(policy._ctx_cache)
    torch.cuda.empty_cache()
    setup = prepare_for_serving(
        policy, device=device, compile_dit=False, offload_text_encoder=True
    )
    assert (
        setup["prepared"]
        and next(policy.text_encoder.parameters()).device.type == "cpu"
    )
    policy._ctx_cache.update(cache)
    print("READY", len(cache), "prompts", policy.config.quantization)
    serve(
        SeededPolicy(policy),
        host="127.0.0.1",
        port=port,
        metadata={"checkpoint": "flux-3-action-droid/fp8r"},
    )


if __name__ == "__main__":
    main()
