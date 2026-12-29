"""One reference camera for every limit that is written in pixels.

The same error of direction covers more pixels in a camera with a longer focal length: a phone filming in
1080p (about 1370 px) shows it 1.4 times as large as the camera the limits were set with, in 4K 2.8 times.
A limit in plain pixels therefore refuses good recordings only because their images are larger. Errors are
compared with the limits as they would look in the reference camera; every camera is converted with its own
focal length, so phones of different kinds can be mixed (AD-102).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .data_structures import CameraCalibration

# The ZED 2i pair in 720p (959.9 and 962.9 px). The limits were chosen with its recordings.
REFERENCE_FOCAL_PX = 961.5
# Error of every joint as the reference camera would show it, in the stored 3D file.
REFERENCE_ERROR_KEY = "reprojection_error_at_reference_focal"


def focal_ratio(camera: CameraCalibration) -> float:
    """How many times larger this camera shows an error than the reference camera.

    Rounded to a hundredth: no limit is known more finely than that, and two cameras of the same model,
    whose measured focal lengths always differ a little, get the same limit.
    """
    focal = float(camera.intrinsic_matrix[0, 0] + camera.intrinsic_matrix[1, 1]) / 2.0
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError(f"{camera.camera_id}: the focal length must be finite and positive")
    return max(round(focal / REFERENCE_FOCAL_PX, 2), 0.01)


def reference_projection(camera: CameraCalibration) -> np.ndarray:
    """The projection into the image the reference camera would have taken; divide points by ``focal_ratio``."""
    projection = np.array(camera.projection_matrix, dtype=float)
    projection[:2] /= focal_ratio(camera)
    return projection


def errors_for_limits(pose_payload: Mapping[str, Any]) -> np.ndarray:
    """Per frame and joint the error to compare with a pixel limit, from a stored 3D file.

    Files written before AD-102 hold only plain pixels, and those are returned: such a run keeps its result.
    """
    values = pose_payload.get(REFERENCE_ERROR_KEY)
    return np.asarray(pose_payload.get("reprojection_error") if values is None else values, dtype=float)


def limits_report(cameras: Mapping[str, CameraCalibration]) -> dict[str, Any]:
    return {
        "reference_focal_px": REFERENCE_FOCAL_PX,
        "focal_ratio": {name: focal_ratio(camera) for name, camera in cameras.items()},
        "meaning": "A limit in pixels holds for the reference focal length; a camera's own limit is that times its ratio.",
    }
