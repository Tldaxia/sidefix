"""Expose the existing OpenPI DROID server as an RPent Pi0.5 endpoint."""

import argparse

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from rpent.components.models.facade import BaseVLAFacade


class Pi05Bridge(BaseVLAFacade):
    def __init__(self, endpoint: str):
        self.policy = WebsocketClientPolicy(endpoint)
        super().__init__()

    def predict(self, obs, options=None):
        state = obs["states"][0]
        request = {
            "observation/exterior_image_1_left": obs["main_images"][0],
            "observation/wrist_image_left": obs["wrist_images"][0],
            "observation/joint_position": state[:7],
            "observation/gripper_position": state[7:],
            "prompt": obs["task_descriptions"][0],
        }
        response = self.policy.infer(request)
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 8 or not np.isfinite(actions).all():
            raise ValueError(
                f"Pi0.5 returned invalid DROID actions with shape {actions.shape}"
            )
        return actions[None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    Pi05Bridge(args.endpoint).serve(
        transport="http", host="127.0.0.1", port=args.port, parent_watch=True
    )
