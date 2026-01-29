import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import os
import sys

import cv2
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from Core.realsense_io import RealSenseIO, RealSenseConfig


# -----------------------------
# User-editable defaults
# -----------------------------

TAG_FAMILY = "36h11"
TAG_SIZE_M = 0.167  # black square width in meters
MIN_TAG_ID = 0
MAX_TAG_ID = 19
SHOW_OVERLAY = True
PRINT_EVERY_N = 10

RS_CFG = RealSenseConfig(
    color_width=640, color_height=480, color_fps=30,
    depth_width=640, depth_height=480, depth_fps=30,
    output_bgr=True,
    min_depth_m=0.15,
    max_depth_m=4.0,
    enable_depth_filters=True,
    enable_spatial_filter=True,
    enable_temporal_filter=True,
    enable_hole_filling=True,
)


def _dict_map() -> Dict[str, int]:
    return {
        "36h11": cv2.aruco.DICT_APRILTAG_36h11,
        "36h10": cv2.aruco.DICT_APRILTAG_36h10,
        "25h9": cv2.aruco.DICT_APRILTAG_25h9,
        "16h5": cv2.aruco.DICT_APRILTAG_16h5,
    }


def _get_dictionary(name: str):
    name = name.strip().lower()
    m = _dict_map()
    if name not in m:
        raise ValueError(f"Unknown AprilTag family '{name}'. Use one of: {', '.join(m.keys())}")
    return cv2.aruco.getPredefinedDictionary(m[name])


def intrinsics_to_camera_matrix(intr: Dict[str, float]) -> np.ndarray:
    return np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def intrinsics_to_dist_coeffs() -> np.ndarray:
    # We do not have distortion from realsense_io; assume zero
    return np.zeros((1, 5), dtype=np.float64)


def rt_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T


def rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    q = np.array([x, y, z, w], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def draw_axes(img_bgr: np.ndarray, intr: Dict[str, float], rvec: np.ndarray, tvec: np.ndarray, axis_len_m: float) -> None:
    K = intrinsics_to_camera_matrix(intr)
    dist = intrinsics_to_dist_coeffs()
    axes = np.float32(
        [
            [0, 0, 0],
            [axis_len_m, 0, 0],
            [0, axis_len_m, 0],
            [0, 0, axis_len_m],
        ]
    )
    imgpts, _ = cv2.projectPoints(axes, rvec, tvec, K, dist)
    o = tuple(np.round(imgpts[0].ravel()).astype(int).tolist())
    px = tuple(np.round(imgpts[1].ravel()).astype(int).tolist())
    py = tuple(np.round(imgpts[2].ravel()).astype(int).tolist())
    pz = tuple(np.round(imgpts[3].ravel()).astype(int).tolist())
    cv2.line(img_bgr, o, px, (0, 0, 255), 2)   # x
    cv2.line(img_bgr, o, py, (0, 255, 0), 2)   # y
    cv2.line(img_bgr, o, pz, (255, 0, 0), 2)   # z


def main() -> None:
    dictionary = _get_dictionary(TAG_FAMILY)
    params = cv2.aruco.DetectorParameters()

    cam = RealSenseIO(RS_CFG)
    cam.start()

    frame_idx = 0
    try:
        while True:
            rgb, depth_m, intr, ts = cam.get_frame()
            frame_idx += 1

            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            if hasattr(cv2.aruco, "ArucoDetector"):
                detector = cv2.aruco.ArucoDetector(dictionary, params)
                corners, ids, _ = detector.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

            vis = rgb.copy()
            if ids is not None and len(ids) > 0:
                for i, tag_id in enumerate(ids.flatten().tolist()):
                    if tag_id < MIN_TAG_ID or tag_id > MAX_TAG_ID:
                        continue
                    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                        [corners[i]], TAG_SIZE_M, intrinsics_to_camera_matrix(intr), intrinsics_to_dist_coeffs()
                    )
                    rvec = rvecs[0]
                    tvec = tvecs[0]

                    if frame_idx % PRINT_EVERY_N == 0:
                        T = rt_to_T(rvec, tvec)
                        q = rot_to_quat_xyzw(T[:3, :3])
                        p = T[:3, 3]
                        print(
                            f"id={tag_id:<2d} p=[{p[0]: .3f},{p[1]: .3f},{p[2]: .3f}] "
                            f"q=[{q[0]: .3f},{q[1]: .3f},{q[2]: .3f},{q[3]: .3f}]"
                        )

                    if SHOW_OVERLAY:
                        cv2.aruco.drawDetectedMarkers(vis, [corners[i]], np.array([tag_id], dtype=np.int32))
                        draw_axes(vis, intr, rvec, tvec, axis_len_m=0.10)
                        cv2.putText(
                            vis,
                            f"id={tag_id}",
                            (int(corners[i][0][0][0]), int(corners[i][0][0][1]) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

            if SHOW_OVERLAY:
                cv2.putText(
                    vis,
                    "axes: x=red, y=green, z=blue",
                    (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("AprilTag detection", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
