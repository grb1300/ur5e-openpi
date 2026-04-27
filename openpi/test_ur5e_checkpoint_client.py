#!/usr/bin/env python3
"""
UR5e-format OpenPI checkpoint inference client.

This does NOT prove task success.
It proves:
  UR5e-format observation -> OpenPI WebSocket server -> action chunk.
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
    return np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)


def make_dummy_ur5e_state():
    return np.array(
        [
            np.random.uniform(-3.14, 3.14),
            np.random.uniform(-1.57, 1.57),
            np.random.uniform(-1.57, 1.57),
            np.random.uniform(-3.14, 3.14),
            np.random.uniform(-1.57, 1.57),
            np.random.uniform(-3.14, 3.14),
            np.random.uniform(0.0, 0.8),
        ],
        dtype=np.float32,
    )


def create_ur5e_observation():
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

    assert obs["observation/image"].shape == (224, 224, 3)
    assert obs["observation/wrist_image"].shape == (224, 224, 3)
    assert obs["observation/image"].dtype == np.uint8
    assert obs["observation/wrist_image"].dtype == np.uint8
    assert obs["observation/state"].shape == (7,)
    assert obs["observation/state"].dtype == np.float32

    return obs


def test_ur5e_inference(host="localhost", port=8000, num_steps=10):
    print("UR5e-format OpenPI WebSocket inference test")
    print("=" * 60)
    print(f"Server: {host}:{port}")
    print(f"Steps:  {num_steps}")
    print()

    try:
        client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        print("Connected to policy server.")
        print()
    except Exception as exc:
        print("FAILED: Could not connect to policy server.")
        print(f"{type(exc).__name__}: {exc}")
        print()
        print("Check:")
        print("  ss -ltnp | grep 8000")
        print("  nvidia-smi")
        return False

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

            if "actions" not in result:
                raise KeyError(f"Server result missing 'actions'. Keys: {list(result.keys())}")

            actions = np.asarray(result["actions"])

            if actions.ndim != 2:
                raise ValueError(f"Expected 2D action chunk, got shape {actions.shape}")

            if actions.shape[1] < 7:
                raise ValueError(f"Expected at least 7 action dims, got {actions.shape[1]}")

            if not np.all(np.isfinite(actions)):
                raise ValueError("Actions contain NaN or Inf")

            ur5e_actions = actions[:, :7]

            success_count += 1

            print(f"Step {step + 1:02d}: OK, {elapsed_ms:.1f} ms")
            print(f"  raw actions shape:  {actions.shape}")
            print(f"  ur5e actions shape: {ur5e_actions.shape}")
            print(f"  first raw action:   {np.array2string(actions[0], precision=4)}")
            print(f"  first UR5e action:  {np.array2string(ur5e_actions[0], precision=4)}")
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
        print()
        print("SUCCESS: Demonstrated OpenPI checkpoint inference with UR5e-formatted observations.")
        print("         Extracted 7D UR5e action candidate from returned action chunk.")
    else:
        print()
        print("PARTIAL: The client/server path did not complete all calls.")

    return success_count == num_steps


if __name__ == "__main__":
    test_ur5e_inference(num_steps=10)
