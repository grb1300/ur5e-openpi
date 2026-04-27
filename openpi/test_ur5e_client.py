#!/usr/bin/env python3
"""
UR5e-specific OpenPI inference test client.

This does NOT prove task success.
It proves that our UR5e observation format can pass through:
UR5e observation -> OpenPI policy server -> action chunk.
"""

import time
import numpy as np

from openpi_client import image_tools
from openpi_client import websocket_client_policy


JOINT_ORDER = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "robotiq_85_left_knuckle_joint",
]


def make_dummy_image(height=480, width=640):
    """Create a dummy camera frame like a RealSense RGB image."""
    return np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)


def make_dummy_ur5e_state():
    """
    Create a realistic-ish 7D UR5e state:
    6 arm joints + 1 Robotiq gripper joint.
    """
    return np.array(
        [
            np.random.uniform(-3.14, 3.14),   # shoulder_pan
            np.random.uniform(-1.57, 1.57),   # shoulder_lift
            np.random.uniform(-1.57, 1.57),   # elbow
            np.random.uniform(-3.14, 3.14),   # wrist_1
            np.random.uniform(-1.57, 1.57),   # wrist_2
            np.random.uniform(-3.14, 3.14),   # wrist_3
            np.random.uniform(0.0, 0.8),      # gripper
        ],
        dtype=np.float32,
    )


def create_ur5e_observation():
    """
    Observation keys must match LeRobotUR5DataConfig / Ur5eInputs:
      observation/image
      observation/wrist_image
      observation/state
      prompt
    """
    base_img = make_dummy_image()
    wrist_img = make_dummy_image()
    state = make_dummy_ur5e_state()

    obs = {
        "observation/image": image_tools.convert_to_uint8(
            image_tools.resize_with_pad(base_img, 224, 224)
        ),
        "observation/wrist_image": image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, 224, 224)
        ),
        "observation/state": state.astype(np.float32),
        "prompt": "pick up the orange block and place it in the green box",
    }

    return obs


def test_ur5e_inference(host="localhost", port=8000, num_steps=10):
    print("UR5e OpenPI WebSocket Inference Test")
    print("=" * 60)
    print(f"Server: {host}:{port}")
    print(f"Steps:  {num_steps}")
    print()

    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)

    timings = []
    success_count = 0

    for step in range(num_steps):
        obs = create_ur5e_observation()

        try:
            t0 = time.time()
            result = client.infer(obs)
            t1 = time.time()

            elapsed_ms = 1000.0 * (t1 - t0)
            timings.append(elapsed_ms)

            actions = np.asarray(result["actions"])
            ur5e_actions = actions[:, :7] if actions.ndim == 2 else actions

            success_count += 1

            print(f"Step {step + 1:02d}: OK, {elapsed_ms:.1f} ms")
            print(f"  raw actions shape:  {actions.shape}")
            print(f"  ur5e actions shape: {ur5e_actions.shape}")

            if actions.ndim == 2:
                print(f"  first raw action:  {np.array2string(actions[0], precision=4)}")
                print(f"  first UR5e action: {np.array2string(ur5e_actions[0], precision=4)}")
            else:
                print("  WARNING: actions are not shaped as expected.")

            print()

        except Exception as exc:
            print(f"Step {step + 1:02d}: FAILED")
            print(f"  {type(exc).__name__}: {exc}")
            break

    print("=" * 60)
    print("SUMMARY")
    print(f"Successful calls: {success_count}/{num_steps}")

    if timings:
        avg_ms = float(np.mean(timings))
        print(f"Average latency: {avg_ms:.1f} ms")
        print(f"Min latency:     {float(np.min(timings)):.1f} ms")
        print(f"Max latency:     {float(np.max(timings)):.1f} ms")
        print(f"Throughput:      {1000.0 / avg_ms:.2f} Hz")

    if success_count == num_steps:
        print("\nSUCCESS: Demonstrated OpenPI server inference with UR5e-formatted observations.")
        print("         Extracted 7D UR5e action candidate from base-model action chunk.")
    else:
        print("\nPARTIAL: The client/server path did not complete all calls.")


if __name__ == "__main__":
    test_ur5e_inference(num_steps=10)
