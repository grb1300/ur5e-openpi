#!/usr/bin/env python3

import os
import time
import traceback
import numpy as np

from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from openpi.policies import droid_policy
from openpi.shared import download


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    stamp("Official OpenPI checkpoint inference test")
    stamp("=" * 60)

    try:
        stamp("Loading config pi05_droid...")
        config = _config.get_config("pi05_droid")
        stamp("Config loaded.")

        stamp("Downloading / resolving checkpoint...")
        checkpoint_dir = download.maybe_download(
            "gs://openpi-assets/checkpoints/pi05_droid"
        )
        stamp(f"Checkpoint resolved: {checkpoint_dir}")

        stamp("Creating trained policy. This is the likely slow/OOM point...")
        t0 = time.time()
        policy = _policy_config.create_trained_policy(config, checkpoint_dir)
        stamp(f"Policy created in {time.time() - t0:.1f} sec.")

        stamp("Creating dummy DROID example...")
        example = droid_policy.make_droid_example()
        stamp(f"Example keys: {list(example.keys())}")

        stamp("Running policy.infer(example). First inference may compile and be slow...")
        t0 = time.time()
        result = policy.infer(example)
        stamp(f"Inference finished in {time.time() - t0:.1f} sec.")

        actions = np.asarray(result["actions"])
        stamp(f"Actions shape: {actions.shape}")
        stamp(f"First action: {np.array2string(actions[0], precision=4)}")
        stamp("SUCCESS: Official OpenPI checkpoint inference works.")

        del policy

    except Exception as exc:
        stamp("FAILED with Python exception:")
        stamp(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    main()