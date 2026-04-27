"""
Transform to convert parquet object arrays to proper 3D numpy arrays for OpenPI compatibility.

The parquet stores images as:
- 1D numpy array with dtype=object
- Each element is a row array (256 pixels, 3 channels each)
- Structure: [array([R,G,B]), array([R,G,B]), ...] for 256 rows

This needs double stacking to reconstruct proper (256, 256, 3) tensor.
"""

import numpy as np
from typing import Dict, Any
import torch

def fix_image(img_data):

    # --- torch tensor ---
    if isinstance(img_data, torch.Tensor):
        img = img_data.detach().cpu().numpy()
        if img.ndim == 3 and img.shape[-1] == 3:
            return img.astype(np.uint8)
        return img

    # --- numpy array ---
    if isinstance(img_data, np.ndarray):
        if img_data.ndim == 3 and img_data.shape[-1] == 3:
            return img_data.astype(np.uint8)
        if img_data.dtype == object:
            img_data = list(img_data)

    # --- list (parquet case) ---
    if isinstance(img_data, list):
        try:
            if isinstance(img_data[0], np.ndarray):
                img = np.stack(img_data)
            else:
                img = np.array(img_data)
        except Exception as e:
            raise RuntimeError(f"Failed to stack image: {e}")

    else:
        raise TypeError(f"Unsupported image type: {type(img_data)}")

    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Invalid image shape after reconstruction: {img.shape}")

    return img.astype(np.uint8)

def ensure_numpy_arrays(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply fix_image to ALL image entries.
    Handles dict-wrapped images (CRITICAL for OpenPI).
    """

    for key in ["image", "wrist_image", "observation/image", "observation/wrist_image"]:
        if key not in data:
            continue

        val = data[key]

        # 🔥 CRITICAL: handle dict case
        if isinstance(val, dict):
            for k in val:
                val[k] = fix_image(val[k])
            data[key] = val
        else:
            data[key] = fix_image(val)

    return data


class ImageTransform:
    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = ensure_numpy_arrays(data)
        if "prompt" not in data:
            data["prompt"] = "pick up the orange block and place it in the green box"
        return data


def get_image_transform():
    """Return the image transform for OpenPI pipeline."""
    return ImageTransform()

if __name__ == "__main__":
    # Test the transform with simulated parquet data
    # Simulate what we observed: 1D object array of row arrays
    test_rows = []
    for i in range(256):
        row = np.random.randint(0, 255, (256, 3), dtype=np.uint8)
        test_rows.append(row)
    
    # This simulates parquet storage format
    test_parquet_format = np.array(test_rows, dtype=object)
    
    print("=== Testing Parquet Format Reconstruction ===")
    print(f"Input type: {type(test_parquet_format)}")
    print(f"Input dtype: {test_parquet_format.dtype}")
    print(f"Input shape: {test_parquet_format.shape}")
    print(f"First row type: {type(test_parquet_format[0])}")
    print(f"First row shape: {test_parquet_format[0].shape}")
    
    # Test reconstruction
    reconstructed = reconstruct_image_from_parquet(test_parquet_format)
    
    print(f"\nReconstructed type: {type(reconstructed)}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Reconstructed dtype: {reconstructed.dtype}")
    
    # Test OpenPI condition
    print(f"OpenPI condition (image.shape[0] == 3): {reconstructed.shape[0] == 3}")
    print(f"Actual image.shape[0]: {reconstructed.shape[0]} (should be 256)")
    
    if reconstructed.shape == (256, 256, 3):
        print("✅ SUCCESS: Ready for OpenPI!")
    else:
        print("❌ FAILED: Wrong shape")
