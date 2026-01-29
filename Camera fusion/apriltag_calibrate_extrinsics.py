import argparse
import json
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as e:
    raise ImportError("pyrealsense2 is required. Install with: pip install pyrealsense2") from e


# -----------------------------
# User-editable defaults
# -----------------------------

DEFAULT_SERIAL1 = ""  # set to cam1 serial (world frame)
DEFAULT_SERIAL2 = ""  # set to cam2 serial
DEFAULT_TAG_ID = 0
DEFAULT_TAG_SIZE_M = 0.167  # black square width in meters
DEFAULT_SAMPLES = 50
DEFAULT_SHOW = True
DEFAULT_OUT = "Camera fusion/extrinsics_cam2_to_cam1.json"


@dataclass
class CameraStream:
    serial: str
    color_width: int = 640
    color_height: int = 480
    color_fps: int = 30

    def __post_init__(self) -> None:
        self.pipeline: Optional[rs.pipeline] = None
        self.profile: Optional[rs.pipeline_profile] = None

    def start(self) -> None:
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.color_width, self.color_height, rs.format.bgr8, self.color_fps)
        self.profile = self.pipeline.start(cfg)

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
            self.profile = None

    def get_frame(self, timeout_ms: int = 5000) -> Tuple[np.ndarray, rs.video_stream_profile]:
        if self.pipeline is None or self.profile is None:
            raise RuntimeError("CameraStream not started")
        frames = self.pipeline.wait_for_frames(timeout_ms)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("Failed to get color frame")
        img = np.asanyarray(color.get_data())
        profile = color.profile.as_video_stream_profile()
        return img, profile


def list_serials() -> List[str]:
    ctx = rs.context()
    serials = []
    for dev in ctx.query_devices():
        serials.append(dev.get_info(rs.camera_info.serial_number))
    return serials


def intrinsics_to_camera_matrix(intr: rs.intrinsics) -> np.ndarray:
    return np.array(
        [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def intrinsics_to_dist_coeffs(intr: rs.intrinsics) -> np.ndarray:
    # RealSense typically provides 5 distortion coefficients
    coeffs = np.array(intr.coeffs, dtype=np.float64)
    return coeffs.reshape(1, -1)


def rt_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ t)
    return T_inv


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


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )
    return R


def average_transforms(transforms: List[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("No transforms to average")
    ts = np.stack([T[:3, 3] for T in transforms], axis=0)
    t_mean = np.mean(ts, axis=0)

    # Average rotation via quaternion mean
    quats = [rot_to_quat_xyzw(T[:3, :3]) for T in transforms]
    q0 = quats[0]
    for i in range(1, len(quats)):
        if float(np.dot(q0, quats[i])) < 0.0:
            quats[i] = -quats[i]
    q_mean = np.mean(np.stack(quats, axis=0), axis=0)
    q_mean = q_mean / max(1e-12, float(np.linalg.norm(q_mean)))

    R_mean = quat_to_rot(q_mean)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_mean
    T[:3, 3] = t_mean
    return T


def detect_tag_pose(
    img_bgr: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    tag_size_m: float,
    tag_id: int,
    dictionary,
    detector_params,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=detector_params)

    if ids is None or len(ids) == 0:
        return None

    # Find requested tag_id
    idx = None
    for i, v in enumerate(ids.flatten().tolist()):
        if int(v) == int(tag_id):
            idx = i
            break
    if idx is None:
        return None

    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        [corners[idx]], tag_size_m, camera_matrix, dist_coeffs
    )
    if rvecs is None or tvecs is None:
        return None

    return rvecs[0], tvecs[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate extrinsics between two RealSense cameras using an AprilTag.")
    parser.add_argument("--serial1", default="", help="Serial of camera 1 (world frame)")
    parser.add_argument("--serial2", default="", help="Serial of camera 2")
    parser.add_argument("--tag-id", type=int, default=DEFAULT_TAG_ID, help="AprilTag ID")
    parser.add_argument("--tag-size-m", type=float, default=DEFAULT_TAG_SIZE_M, help="Tag size in meters (black square width)")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="Number of valid samples to average")
    parser.add_argument("--show", action="store_true", help="Show detection windows")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSON file")
    args = parser.parse_args()

    serial1 = args.serial1.strip() or DEFAULT_SERIAL1.strip()
    serial2 = args.serial2.strip() or DEFAULT_SERIAL2.strip()
    show = bool(args.show) or bool(DEFAULT_SHOW)

    if not serial1 or not serial2:
        serials = list_serials()
        print("Available RealSense serials:")
        for s in serials:
            print(f"  {s}")
        print("\nRe-run with --serial1 and --serial2")
        return

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()

    cam1 = CameraStream(serial=serial1)
    cam2 = CameraStream(serial=serial2)
    cam1.start()
    cam2.start()

    transforms: List[np.ndarray] = []

    try:
        print("Collecting samples. Hold the tag visible in both cameras...")
        while len(transforms) < args.samples:
            img1, prof1 = cam1.get_frame()
            img2, prof2 = cam2.get_frame()

            intr1 = prof1.get_intrinsics()
            intr2 = prof2.get_intrinsics()

            K1 = intrinsics_to_camera_matrix(intr1)
            K2 = intrinsics_to_camera_matrix(intr2)
            d1 = intrinsics_to_dist_coeffs(intr1)
            d2 = intrinsics_to_dist_coeffs(intr2)

            pose1 = detect_tag_pose(img1, K1, d1, args.tag_size_m, args.tag_id, dictionary, params)
            pose2 = detect_tag_pose(img2, K2, d2, args.tag_size_m, args.tag_id, dictionary, params)

            if pose1 is not None and pose2 is not None:
                rvec1, tvec1 = pose1
                rvec2, tvec2 = pose2

                T_cam1_from_tag = rt_to_T(rvec1, tvec1)
                T_cam2_from_tag = rt_to_T(rvec2, tvec2)

                T_cam1_from_cam2 = T_cam1_from_tag @ invert_T(T_cam2_from_tag)
                transforms.append(T_cam1_from_cam2)

                print(f"  sample {len(transforms)}/{args.samples}")

            if show:
                cv2.imshow("cam1", img1)
                cv2.imshow("cam2", img2)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break

        if not transforms:
            raise RuntimeError("No valid samples collected. Ensure the tag is visible to both cameras.")

        T_avg = average_transforms(transforms)
        R = T_avg[:3, :3]
        t = T_avg[:3, 3]

        out = {
            "serial_cam1": serial1,
            "serial_cam2": serial2,
            "tag_id": int(args.tag_id),
            "tag_size_m": float(args.tag_size_m),
            "num_samples": int(len(transforms)),
            "T_cam1_from_cam2": T_avg.tolist(),
            "R_cam1_from_cam2": R.tolist(),
            "t_cam1_from_cam2": t.tolist(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        print(f"Saved extrinsics to: {args.out}")

    finally:
        cam1.stop()
        cam2.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
