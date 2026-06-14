#!/usr/bin/env python3
"""
Simple synthetic-phantom test for AP and lateral topogram generation.

Run:
    python test_synthetic_phantom.py
"""

from pathlib import Path

import numpy as np

from reconstruct_topogram import (
    LPS_LEFT,
    LPS_POSTERIOR,
    LPS_SUPERIOR,
    generate_projection,
    postprocess_topogram,
    save_output,
)


def make_phantom(shape=(64, 80, 96)) -> np.ndarray:
    z, y, x = np.indices(shape)
    cz, cy, cx = (np.asarray(shape) - 1) / 2.0

    body = (
        ((z - cz) / 27.0) ** 2
        + ((y - cy) / 30.0) ** 2
        + ((x - cx) / 38.0) ** 2
        <= 1.0
    )
    bone_left = (
        ((z - cz + 4.0) / 18.0) ** 2
        + ((y - cy) / 7.0) ** 2
        + ((x - cx - 13.0) / 7.0) ** 2
        <= 1.0
    )
    bone_right = (
        ((z - cz + 4.0) / 18.0) ** 2
        + ((y - cy) / 7.0) ** 2
        + ((x - cx + 13.0) / 7.0) ** 2
        <= 1.0
    )

    phantom = np.full(shape, -1000.0, dtype=np.float32)
    phantom[body] = 40.0
    phantom[bone_left | bone_right] = 900.0
    return phantom


def main() -> int:
    volume = make_phantom()
    spacing = (2.0, 1.25, 1.25)
    axis_directions = np.stack([LPS_SUPERIOR, LPS_POSTERIOR, LPS_LEFT], axis=0)

    ap = generate_projection(
        volume,
        spacing,
        axis_directions=axis_directions,
        view="AP",
        method="attenuation",
    )
    lateral = generate_projection(
        volume,
        spacing,
        axis_directions=axis_directions,
        view="left-lateral",
        method="attenuation",
    )

    assert ap.image.shape == (volume.shape[0], volume.shape[2]), ap.image.shape
    assert lateral.image.shape == (volume.shape[0], volume.shape[1]), lateral.image.shape
    assert ap.spacing == (spacing[0], spacing[2]), ap.spacing
    assert lateral.spacing == (spacing[0], spacing[1]), lateral.spacing

    center_ap = ap.image[ap.image.shape[0] // 2, ap.image.shape[1] // 2]
    corner_ap = ap.image[0, 0]
    assert center_ap > corner_ap, "AP projection center should attenuate more than air corner."

    out_dir = Path("synthetic_test_outputs")
    out_dir.mkdir(exist_ok=True)
    save_output(postprocess_topogram(ap), out_dir / "synthetic_AP.png", projection=ap)
    save_output(
        postprocess_topogram(lateral),
        out_dir / "synthetic_left_lateral.png",
        projection=lateral,
    )

    print("Synthetic phantom test passed.")
    print(f"AP shape: {ap.image.shape}, spacing: {ap.spacing}")
    print(f"Lateral shape: {lateral.image.shape}, spacing: {lateral.spacing}")
    print(f"Wrote preview PNGs to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
