import argparse
import json
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import os
import sys

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as e:
    raise ImportError("pyrealsense2 is required. Install with: pip install pyrealsense2") from e

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from Core.segmentation import Segmenter, DepthCCConfig, YoloSegConfig
from Core.pose_from_depth import PoseFromDepthConfig, PoseEstimate, estimate_pose_from_mask_depth


# -----------------------------
# User-editable defaults
# -----------------------------

DEFAULT_SERIAL1 = ""  # set to cam1 serial (world frame)
DEFAULT_SERIAL2 = ""  # set to cam2 serial
DEFAULT_EXTRINSICS = "Camera fusion/extrinsics_cam2_to_cam1.json"
DEFAULT_MODE = "yolo"
DEFAULT_PRINT_EVERY = 10
DEFAULT_TRACKING_ENABLED = True
DEFAULT_TRACK_DIST = 0.20
DEFAULT_TRACK_MAX_AGE = 1.0
DEFAULT_TRACK_MAX = 30
DEFAULT_SMOOTH_POS_ALPHA = 0.35
DEFAULT_SMOOTH_ROT_ALPHA = 0.35
DEFAULT_TRACK_VIZ = True
DEFAULT_AUTO_SELECT_SERIALS = True
DEFAULT_FRAME_TIMEOUT_MS = 15000
DEFAULT_WARMUP_FRAMES = 15
DEFAULT_DEBUG = True
DEFAULT_PERCAM_PRINT = True
DEFAULT_DRAW_AXES = True
DEFAULT_AXIS_LENGTH_M = 0.10
DEFAULT_SHOW_LEGEND = True
DEFAULT_COLOR_LABELS = True
DEFAULT_DRAW_MASKS = True
DEFAULT_DRAW_BBOXES = True


@dataclass
class RealSenseConfig:
    color_width: int = 640
    color_height: int = 480
    color_fps: int = 30
    depth_width: int = 640
    depth_height: int = 480
    depth_fps: int = 30
    min_depth_m: float = 0.15
    max_depth_m: float = 4.0
    output_bgr: bool = True
    enable_depth_filters: bool = True
    enable_spatial_filter: bool = True
    enable_temporal_filter: bool = True
    enable_hole_filling: bool = True


class RealSenseDevice:
    def __init__(self, serial: str, cfg: Optional[RealSenseConfig] = None) -> None:
        self.serial = serial
        self.cfg = cfg or RealSenseConfig()
        self._pipeline: Optional[rs.pipeline] = None
        self._profile: Optional[rs.pipeline_profile] = None
        self._align: Optional[rs.align] = None
        self._depth_scale: Optional[float] = None
        self._intrinsics: Optional[Dict[str, float]] = None
        self._spatial = None
        self._temporal = None
        self._hole_filling = None

    @property
    def intrinsics(self) -> Dict[str, float]:
        if self._intrinsics is None:
            raise RuntimeError("Intrinsics not available yet")
        return dict(self._intrinsics)

    def start(self) -> None:
        self._pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.cfg.color_width, self.cfg.color_height, rs.format.rgb8, self.cfg.color_fps)
        cfg.enable_stream(rs.stream.depth, self.cfg.depth_width, self.cfg.depth_height, rs.format.z16, self.cfg.depth_fps)
        self._profile = self._pipeline.start(cfg)
        self._align = rs.align(rs.stream.color)

        dev = self._profile.get_device()
        depth_sensor = dev.first_depth_sensor()
        self._depth_scale = depth_sensor.get_depth_scale()

        color_stream = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self._intrinsics = {
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "width": float(intr.width),
            "height": float(intr.height),
        }

        if self.cfg.enable_depth_filters:
            if self.cfg.enable_spatial_filter:
                self._spatial = rs.spatial_filter()
                self._spatial.set_option(rs.option.filter_magnitude, 2)
                self._spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
                self._spatial.set_option(rs.option.filter_smooth_delta, 20)
                self._spatial.set_option(rs.option.holes_fill, 0)
            if self.cfg.enable_temporal_filter:
                self._temporal = rs.temporal_filter()
                self._temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
                self._temporal.set_option(rs.option.filter_smooth_delta, 20)
            if self.cfg.enable_hole_filling:
                self._hole_filling = rs.hole_filling_filter()

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
        self._pipeline = None
        self._profile = None
        self._align = None

    def _apply_depth_filters(self, depth_frame: rs.depth_frame) -> rs.depth_frame:
        frame = depth_frame
        if self.cfg.enable_depth_filters:
            if self._spatial is not None:
                frame = self._spatial.process(frame)
            if self._temporal is not None:
                frame = self._temporal.process(frame)
            if self._hole_filling is not None:
                frame = self._hole_filling.process(frame)
        return frame

    def get_frame(self, timeout_ms: int = 5000) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        if self._pipeline is None or self._align is None or self._depth_scale is None:
            raise RuntimeError("Device not started")
        frames = self._pipeline.wait_for_frames(timeout_ms)
        aligned = self._align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to retrieve frames")

        depth_frame = self._apply_depth_filters(depth_frame)

        color = np.asanyarray(color_frame.get_data())
        depth_z16 = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth_m = depth_z16 * float(self._depth_scale)

        depth_m = np.where(
            (depth_m >= self.cfg.min_depth_m) & (depth_m <= self.cfg.max_depth_m),
            depth_m,
            0.0,
        ).astype(np.float32)

        if self.cfg.output_bgr:
            color = color[:, :, ::-1].copy()

        return color, depth_m, self.intrinsics

    def try_get_frame(self) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, float]]]:
        """
        Non-blocking frame fetch. Returns None if no frames are available.
        """
        if self._pipeline is None or self._align is None or self._depth_scale is None:
            raise RuntimeError("Device not started")
        frames = self._pipeline.poll_for_frames()
        if not frames:
            return None
        aligned = self._align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None
        depth_frame = self._apply_depth_filters(depth_frame)
        color = np.asanyarray(color_frame.get_data())
        depth_z16 = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth_m = depth_z16 * float(self._depth_scale)
        depth_m = np.where(
            (depth_m >= self.cfg.min_depth_m) & (depth_m <= self.cfg.max_depth_m),
            depth_m,
            0.0,
        ).astype(np.float32)
        if self.cfg.output_bgr:
            color = color[:, :, ::-1].copy()
        return color, depth_m, self.intrinsics


@dataclass
class DetectedObj:
    label: str
    score: float
    pose: PoseEstimate
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    color_label: Optional[str] = None


@dataclass
class Track:
    track_id: int
    label: str
    score: float
    pose: PoseEstimate
    last_seen_s: float
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    color_label: Optional[str] = None


def load_extrinsics(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    T = np.array(data["T_cam1_from_cam2"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T_cam1_from_cam2 must be 4x4")
    return T


def transform_pose(T: np.ndarray, pose: PoseEstimate) -> PoseEstimate:
    R = T[:3, :3]
    t = T[:3, 3]
    p = R @ pose.position_m + t
    R_new = R @ pose.rotation_matrix

    # Quaternion from rotation matrix
    from Core.pose_from_depth import _rotation_matrix_to_quaternion_xyzw  # type: ignore
    q = _rotation_matrix_to_quaternion_xyzw(R_new)

    return PoseEstimate(
        position_m=p,
        quaternion_xyzw=q,
        rotation_matrix=R_new,
        num_points=pose.num_points,
        confidence=pose.confidence,
        flags=pose.flags,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return (q / n).astype(np.float64)


def quat_nlerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    return quat_normalize(q)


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


def associate_and_fuse(
    objs1: List[DetectedObj],
    objs2: List[DetectedObj],
    dist_thresh_m: float = 0.15,
) -> List[DetectedObj]:
    fused: List[DetectedObj] = []
    used2 = set()

    for o1 in objs1:
        best_j = None
        best_d = 1e9
        for j, o2 in enumerate(objs2):
            if j in used2:
                continue
            if o1.label != o2.label:
                continue
            d = float(np.linalg.norm(o1.pose.position_m - o2.pose.position_m))
            if d < best_d:
                best_d = d
                best_j = j

        if best_j is None or best_d > dist_thresh_m:
            fused.append(o1)
            continue

        o2 = objs2[best_j]
        used2.add(best_j)

        w1 = max(1e-3, float(o1.pose.confidence))
        w2 = max(1e-3, float(o2.pose.confidence))
        w = w1 + w2
        pos = (w1 * o1.pose.position_m + w2 * o2.pose.position_m) / w
        alpha = w2 / w
        q = quat_nlerp(o1.pose.quaternion_xyzw, o2.pose.quaternion_xyzw, alpha)

        fused_pose = PoseEstimate(
            position_m=pos,
            quaternion_xyzw=q,
            rotation_matrix=quat_to_rot(q),
            num_points=o1.pose.num_points + o2.pose.num_points,
            confidence=min(1.0, (o1.pose.confidence + o2.pose.confidence) * 0.5),
            flags={
                "fusion": True,
                "cam1": True,
                "cam2": True,
            },
        )
        fused.append(
            DetectedObj(
                label=o1.label,
                score=max(o1.score, o2.score),
                pose=fused_pose,
                bbox_xyxy=o1.bbox_xyxy,
            )
        )

    for j, o2 in enumerate(objs2):
        if j not in used2:
            fused.append(o2)

    return fused


def project_point_to_image(point_cam: np.ndarray, intr: Dict[str, float]) -> Optional[Tuple[int, int]]:
    z = float(point_cam[2])
    if z <= 1e-6:
        return None
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    u = (float(point_cam[0]) * fx / z) + cx
    v = (float(point_cam[1]) * fy / z) + cy
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return int(round(u)), int(round(v))


def project_points_to_image(points_cam: np.ndarray, intr: Dict[str, float]) -> np.ndarray:
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    pts = points_cam.astype(np.float64)
    z = np.clip(pts[:, 2], 1e-9, None)
    u = (pts[:, 0] * fx / z) + cx
    v = (pts[:, 1] * fy / z) + cy
    return np.stack([u, v], axis=1)


def draw_axes(
    img_bgr: np.ndarray,
    intr: Dict[str, float],
    position_m: np.ndarray,
    rotation_matrix: np.ndarray,
    axis_length_m: float,
) -> None:
    origin = position_m.reshape(1, 3).astype(np.float32)
    R = rotation_matrix.astype(np.float64)
    axes_pts = np.stack(
        [
            origin[0],
            origin[0] + axis_length_m * R[:, 0],
            origin[0] + axis_length_m * R[:, 1],
            origin[0] + axis_length_m * R[:, 2],
        ],
        axis=0,
    ).astype(np.float32)
    uv = project_points_to_image(axes_pts, intr)
    uv_i = np.round(uv).astype(int)
    o = tuple(uv_i[0].tolist())
    px = tuple(uv_i[1].tolist())
    py = tuple(uv_i[2].tolist())
    pz = tuple(uv_i[3].tolist())
    cv2.line(img_bgr, o, px, (0, 0, 255), 2)   # x
    cv2.line(img_bgr, o, py, (0, 255, 0), 2)   # y
    cv2.line(img_bgr, o, pz, (255, 0, 0), 2)   # z


def draw_mask_overlay(img_bgr: np.ndarray, mask: np.ndarray, color_bgr: Tuple[int, int, int], alpha: float = 0.30) -> np.ndarray:
    out = img_bgr.copy()
    if mask.dtype != bool:
        mask = mask.astype(bool)
    overlay = np.zeros_like(out, dtype=np.uint8)
    overlay[mask] = np.array(color_bgr, dtype=np.uint8)
    out = cv2.addWeighted(out, 1.0, overlay, alpha, 0.0)
    return out


def classify_color_hsv(mask: np.ndarray, img_bgr: np.ndarray) -> str:
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if not np.any(mask):
        return "unknown"

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0][mask]
    s = hsv[:, :, 1][mask]
    v = hsv[:, :, 2][mask]

    if h.size == 0:
        return "unknown"

    h_med = float(np.median(h))
    s_med = float(np.median(s))
    v_med = float(np.median(v))

    # Achromatic colors
    if v_med < 50:
        return "black"
    if s_med < 40 and v_med > 180:
        return "white"
    if s_med < 40:
        return "gray"

    # Hue-based
    if h_med < 10 or h_med >= 170:
        return "red"
    if h_med < 25:
        return "orange"
    if h_med < 35:
        return "yellow"
    if h_med < 85:
        return "green"
    if h_med < 130:
        return "blue"
    if h_med < 160:
        return "purple"
    return "pink"


def _random_color_from_id(track_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 9973 + 12345)
    c = rng.integers(low=50, high=230, size=(3,), dtype=np.int32)
    return int(c[0]), int(c[1]), int(c[2])


def _labels_match(a: str, b: str) -> bool:
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a or not b:
        return True
    if a == "unknown" or b == "unknown":
        return True
    return a == b


def _associate_tracks(
    tracks: List[Track],
    dets: List[DetectedObj],
    dist_thresh_m: float,
) -> Tuple[Dict[int, int], List[int], List[int]]:
    if not tracks or not dets:
        return {}, list(range(len(tracks))), list(range(len(dets)))

    M = len(tracks)
    N = len(dets)
    cost = np.full((M, N), fill_value=np.inf, dtype=np.float64)

    for ti, tr in enumerate(tracks):
        for di, d in enumerate(dets):
            if not _labels_match(tr.label, d.label):
                continue
            dist = float(np.linalg.norm(tr.pose.position_m - d.pose.position_m))
            if dist > dist_thresh_m:
                continue
            cost[ti, di] = dist

    matches: Dict[int, int] = {}
    used_tracks = set()
    used_dets = set()

    while True:
        ti, di = np.unravel_index(np.argmin(cost), cost.shape)
        best = float(cost[ti, di])
        if not np.isfinite(best):
            break
        if ti in used_tracks or di in used_dets:
            cost[ti, di] = np.inf
            continue
        matches[ti] = di
        used_tracks.add(ti)
        used_dets.add(di)
        cost[ti, :] = np.inf
        cost[:, di] = np.inf

    unmatched_tracks = [i for i in range(M) if i not in used_tracks]
    unmatched_dets = [j for j in range(N) if j not in used_dets]
    return matches, unmatched_tracks, unmatched_dets


def _update_tracks(
    tracks: List[Track],
    detections: List[DetectedObj],
    now_s: float,
    next_id: int,
    dist_thresh_m: float,
    smooth_pos_alpha: float,
    smooth_rot_alpha: float,
    max_age_s: float,
    max_tracks: int,
) -> Tuple[List[Track], int]:
    matches, unmatched_tracks, unmatched_dets = _associate_tracks(tracks, detections, dist_thresh_m)

    for ti, di in matches.items():
        tr = tracks[ti]
        det = detections[di]
        pos = (1.0 - smooth_pos_alpha) * tr.pose.position_m + smooth_pos_alpha * det.pose.position_m
        q = quat_nlerp(tr.pose.quaternion_xyzw, det.pose.quaternion_xyzw, smooth_rot_alpha)
        R = quat_to_rot(q)
        tr.pose = PoseEstimate(
            position_m=pos.astype(np.float64),
            quaternion_xyzw=q.astype(np.float64),
            rotation_matrix=R.astype(np.float64),
            num_points=det.pose.num_points,
            confidence=det.pose.confidence,
            flags=det.pose.flags,
        )
        tr.label = det.label
        tr.score = det.score
        tr.last_seen_s = now_s
        tr.bbox_xyxy = det.bbox_xyxy if det.bbox_xyxy is not None else tr.bbox_xyxy
        tr.color_label = det.color_label

    for di in unmatched_dets:
        det = detections[di]
        tracks.append(
            Track(
                track_id=next_id,
                label=det.label,
                score=det.score,
                pose=det.pose,
                last_seen_s=now_s,
                bbox_xyxy=det.bbox_xyxy,
                color_label=det.color_label,
            )
        )
        next_id += 1

    tracks = [t for t in tracks if (now_s - t.last_seen_s) <= max_age_s]
    tracks.sort(key=lambda t: t.last_seen_s, reverse=True)
    tracks = tracks[: max_tracks]

    return tracks, next_id


def list_serials() -> List[str]:
    ctx = rs.context()
    serials = []
    for dev in ctx.query_devices():
        serials.append(dev.get_info(rs.camera_info.serial_number))
    return serials


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-camera perception and fuse poses in cam1 frame.")
    parser.add_argument("--serial1", default="", help="Serial of camera 1 (world frame)")
    parser.add_argument("--serial2", default="", help="Serial of camera 2")
    parser.add_argument("--extrinsics", default=DEFAULT_EXTRINSICS, help="Extrinsics JSON")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=["yolo", "depth_cc"], help="Segmentation mode")
    parser.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    parser.add_argument("--no-tracking", action="store_true", help="Disable fused-frame tracking")
    parser.add_argument("--track-dist", type=float, default=DEFAULT_TRACK_DIST, help="Track association distance (m)")
    parser.add_argument("--track-max-age", type=float, default=DEFAULT_TRACK_MAX_AGE, help="Track max age (s)")
    parser.add_argument("--track-max", type=int, default=DEFAULT_TRACK_MAX, help="Max tracks to keep")
    parser.add_argument("--smooth-pos-alpha", type=float, default=DEFAULT_SMOOTH_POS_ALPHA, help="Position smoothing alpha")
    parser.add_argument("--smooth-rot-alpha", type=float, default=DEFAULT_SMOOTH_ROT_ALPHA, help="Rotation smoothing alpha")
    parser.add_argument("--no-track-viz", action="store_true", help="Disable track ID overlay")
    parser.add_argument("--no-auto-serials", action="store_true", help="Disable auto-selecting first two cameras")
    parser.add_argument("--frame-timeout-ms", type=int, default=DEFAULT_FRAME_TIMEOUT_MS, help="Frame wait timeout (ms)")
    parser.add_argument("--warmup-frames", type=int, default=DEFAULT_WARMUP_FRAMES, help="Frames to drop after start")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--no-percam-print", action="store_true", help="Disable per-camera pose print")
    parser.add_argument("--no-axes", action="store_true", help="Disable axis overlay")
    parser.add_argument("--axis-length-m", type=float, default=DEFAULT_AXIS_LENGTH_M, help="Axis length (m)")
    parser.add_argument("--no-legend", action="store_true", help="Disable axes legend")
    parser.add_argument("--no-color-labels", action="store_true", help="Disable color labeling")
    parser.add_argument("--no-masks", action="store_true", help="Disable mask overlays")
    parser.add_argument("--no-bboxes", action="store_true", help="Disable bbox overlays")
    args = parser.parse_args()

    serial1 = args.serial1.strip() or DEFAULT_SERIAL1.strip()
    serial2 = args.serial2.strip() or DEFAULT_SERIAL2.strip()
    enable_tracking = (not args.no_tracking) and bool(DEFAULT_TRACKING_ENABLED)
    enable_track_viz = (not args.no_track_viz) and bool(DEFAULT_TRACK_VIZ)
    debug = bool(args.debug) or bool(DEFAULT_DEBUG)
    enable_percam_print = (not args.no_percam_print) and bool(DEFAULT_PERCAM_PRINT)
    enable_axes = (not args.no_axes) and bool(DEFAULT_DRAW_AXES)
    axis_length_m = float(args.axis_length_m)
    enable_legend = (not args.no_legend) and bool(DEFAULT_SHOW_LEGEND)
    enable_color_labels = (not args.no_color_labels) and bool(DEFAULT_COLOR_LABELS)
    enable_masks = (not args.no_masks) and bool(DEFAULT_DRAW_MASKS)
    enable_bboxes = (not args.no_bboxes) and bool(DEFAULT_DRAW_BBOXES)

    if not serial1 or not serial2:
        serials = list_serials()
        if DEFAULT_AUTO_SELECT_SERIALS and not args.no_auto_serials and len(serials) >= 2:
            serial1 = serials[0]
            serial2 = serials[1]
            print(f"Auto-selected serials: {serial1}, {serial2}")
        else:
            print("Available RealSense serials:")
            for s in serials:
                print(f"  {s}")
            print("\nRe-run with --serial1 and --serial2")
            return

    T_cam1_from_cam2 = load_extrinsics(args.extrinsics)

    rs_cfg = RealSenseConfig()
    cam1 = RealSenseDevice(serial1, rs_cfg)
    cam2 = RealSenseDevice(serial2, rs_cfg)

    if args.mode == "yolo":
        yolo_model = os.path.join(_ROOT, "Core", "yolov8n-seg.pt")
        seg1 = Segmenter(mode="yolo", yolo_cfg=YoloSegConfig(model=yolo_model))
        seg2 = Segmenter(mode="yolo", yolo_cfg=YoloSegConfig(model=yolo_model))
    else:
        seg1 = Segmenter(mode="depth_cc", depth_cc_cfg=DepthCCConfig())
        seg2 = Segmenter(mode="depth_cc", depth_cc_cfg=DepthCCConfig())

    pose_cfg = PoseFromDepthConfig()

    if debug:
        print("Starting cameras...")
    cam1.start()
    cam2.start()
    if debug:
        print("Cameras started. Warming up...")

    warmup = max(0, int(args.warmup_frames))
    for _ in range(warmup):
        cam1.try_get_frame()
        cam2.try_get_frame()
    if debug:
        print("Warmup complete. Entering main loop.")

    frame_idx = 0
    tracks: List[Track] = []
    next_track_id = 1
    try:
        while True:
            try:
                rgb1, depth1, intr1 = cam1.get_frame(timeout_ms=int(args.frame_timeout_ms))
            except RuntimeError as e:
                if debug:
                    print(f"cam1 timeout: {e}")
                continue

            try:
                rgb2, depth2, intr2 = cam2.get_frame(timeout_ms=int(args.frame_timeout_ms))
            except RuntimeError as e:
                if debug:
                    print(f"cam2 timeout: {e}")
                continue

            segs1 = seg1.segment(rgb1, depth1)
            segs2 = seg2.segment(rgb2, depth2)

            objs1: List[DetectedObj] = []
            for s in segs1:
                pose = estimate_pose_from_mask_depth(s.mask, depth1, intr1, cfg=pose_cfg, prev_rotation_matrix=None)
                color_label = classify_color_hsv(s.mask, rgb1) if enable_color_labels else None
                objs1.append(
                    DetectedObj(
                        label=s.label,
                        score=float(s.score),
                        pose=pose,
                        bbox_xyxy=s.bbox_xyxy,
                        color_label=color_label,
                    )
                )

            objs2: List[DetectedObj] = []
            objs2_cam: List[DetectedObj] = []
            for s in segs2:
                pose = estimate_pose_from_mask_depth(s.mask, depth2, intr2, cfg=pose_cfg, prev_rotation_matrix=None)
                color_label = classify_color_hsv(s.mask, rgb2) if enable_color_labels else None
                objs2_cam.append(
                    DetectedObj(
                        label=s.label,
                        score=float(s.score),
                        pose=pose,
                        bbox_xyxy=s.bbox_xyxy,
                        color_label=color_label,
                    )
                )
                pose_world = transform_pose(T_cam1_from_cam2, pose)
                objs2.append(
                    DetectedObj(
                        label=s.label,
                        score=float(s.score),
                        pose=pose_world,
                        bbox_xyxy=None,
                        color_label=color_label,
                    )
                )

            fused = associate_and_fuse(objs1, objs2, dist_thresh_m=0.20)
            now_s = time.time()
            if enable_tracking:
                tracks, next_track_id = _update_tracks(
                    tracks=tracks,
                    detections=fused,
                    now_s=now_s,
                    next_id=next_track_id,
                    dist_thresh_m=float(args.track_dist),
                    smooth_pos_alpha=float(args.smooth_pos_alpha),
                    smooth_rot_alpha=float(args.smooth_rot_alpha),
                    max_age_s=float(args.track_max_age),
                    max_tracks=int(args.track_max),
                )

            frame_idx += 1
            if args.print_every > 0 and (frame_idx % args.print_every == 0):
                if enable_percam_print:
                    print("\nCamera 1 detections (cam1 frame):")
                    for o in objs1:
                        p = o.pose.position_m
                        q = o.pose.quaternion_xyzw
                        cl = f" color={o.color_label}" if o.color_label else ""
                        print(
                            f"  {o.label:12s} "
                            f"p=[{p[0]: .3f},{p[1]: .3f},{p[2]: .3f}] "
                            f"q=[{q[0]: .3f},{q[1]: .3f},{q[2]: .3f},{q[3]: .3f}] "
                            f"conf={o.pose.confidence:.2f}{cl}"
                        )
                    print("Camera 2 detections (cam2 frame):")
                    for o in objs2_cam:
                        p = o.pose.position_m
                        q = o.pose.quaternion_xyzw
                        cl = f" color={o.color_label}" if o.color_label else ""
                        print(
                            f"  {o.label:12s} "
                            f"p=[{p[0]: .3f},{p[1]: .3f},{p[2]: .3f}] "
                            f"q=[{q[0]: .3f},{q[1]: .3f},{q[2]: .3f},{q[3]: .3f}] "
                            f"conf={o.pose.confidence:.2f}{cl}"
                        )
                if enable_tracking:
                    print("\nTracks (cam1 frame):")
                    for tr in tracks:
                        p = tr.pose.position_m
                        q = tr.pose.quaternion_xyzw
                        cl = f" color={tr.color_label}" if tr.color_label else ""
                        print(
                            f"  id={tr.track_id:<3d} {tr.label:12s} "
                            f"p=[{p[0]: .3f},{p[1]: .3f},{p[2]: .3f}] "
                            f"q=[{q[0]: .3f},{q[1]: .3f},{q[2]: .3f},{q[3]: .3f}] "
                            f"conf={tr.pose.confidence:.2f}{cl}"
                        )
                else:
                    print("\nFused objects (cam1 frame):")
                    for o in fused:
                        p = o.pose.position_m
                        print(
                            f"  {o.label:12s} p=[{p[0]: .3f},{p[1]: .3f},{p[2]: .3f}] conf={o.pose.confidence:.2f}"
                        )

            vis1 = rgb1.copy()
            vis2 = rgb2.copy()

            if enable_masks:
                for s in segs1:
                    color = _random_color_from_id(abs(hash(s.label)) & 0xFFFFFFFF)
                    vis1 = draw_mask_overlay(vis1, s.mask, color, alpha=0.30)
                for s in segs2:
                    color = _random_color_from_id(abs(hash(s.label)) & 0xFFFFFFFF)
                    vis2 = draw_mask_overlay(vis2, s.mask, color, alpha=0.30)

            if enable_bboxes:
                for s in segs1:
                    color = _random_color_from_id(abs(hash(s.label)) & 0xFFFFFFFF)
                    x1, y1, x2, y2 = s.bbox_xyxy
                    cv2.rectangle(vis1, (x1, y1), (x2, y2), color, 2)
                for s in segs2:
                    color = _random_color_from_id(abs(hash(s.label)) & 0xFFFFFFFF)
                    x1, y1, x2, y2 = s.bbox_xyxy
                    cv2.rectangle(vis2, (x1, y1), (x2, y2), color, 2)

            if enable_axes:
                for o in objs1:
                    draw_axes(vis1, intr1, o.pose.position_m, o.pose.rotation_matrix, axis_length_m)
                for o in objs2_cam:
                    draw_axes(vis2, intr2, o.pose.position_m, o.pose.rotation_matrix, axis_length_m)
                if enable_legend:
                    cv2.putText(
                        vis1,
                        "axes: x=red, y=green, z=blue",
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        vis2,
                        "axes: x=red, y=green, z=blue",
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            if enable_tracking and enable_track_viz:
                h, w = vis1.shape[:2]
                for tr in tracks:
                    color = _random_color_from_id(tr.track_id)
                    if tr.bbox_xyxy is not None:
                        x1, y1, x2, y2 = tr.bbox_xyxy
                        cv2.rectangle(vis1, (x1, y1), (x2, y2), color, 2)
                    uv = project_point_to_image(tr.pose.position_m, intr1)
                    if uv is None:
                        continue
                    u, v = uv
                    if 0 <= u < w and 0 <= v < h:
                        cv2.circle(vis1, (u, v), 4, color, -1)
                        if tr.color_label:
                            label = f"id={tr.track_id} {tr.label} {tr.color_label}"
                        else:
                            label = f"id={tr.track_id} {tr.label}"
                        if tr.bbox_xyxy is not None:
                            x1, y1, x2, y2 = tr.bbox_xyxy
                            tx, ty = x1, max(0, y1 - 8)
                        else:
                            tx, ty = u + 6, v - 6
                        cv2.putText(
                            vis1,
                            label,
                            (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2,
                            cv2.LINE_AA,
                        )

            cv2.imshow("cam1", vis1)
            cv2.imshow("cam2", vis2)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    finally:
        cam1.stop()
        cam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
