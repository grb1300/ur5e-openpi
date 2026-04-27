#!/usr/bin/env python3

import time
import numpy as np

from openpi.policies import droid_policy
from openpi_client import websocket_client_policy


def main(host="localhost", port=8000, num_steps=5):
    print("Official pi05_droid WebSocket inference test")
    print("=" * 60)

    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)

    timings = []

    for i in range(num_steps):
        obs = droid_policy.make_droid_example()

        t0 = time.time()
        result = client.infer(obs)
        t1 = time.time()

        actions = np.asarray(result["actions"])
        timings.append((t1 - t0) * 1000.0)

        print(f"Step {i+1:02d}: OK")
        print(f"  actions shape: {actions.shape}")
        print(f"  first action: {np.array2string(actions[0], precision=4)}")
        print(f"  latency: {timings[-1]:.1f} ms")
        print()

    print("=" * 60)
    print("SUMMARY")
    print(f"Average latency: {np.mean(timings):.1f} ms")
    print("SUCCESS: Official OpenPI WebSocket inference works.")


if __name__ == "__main__":
    main()
