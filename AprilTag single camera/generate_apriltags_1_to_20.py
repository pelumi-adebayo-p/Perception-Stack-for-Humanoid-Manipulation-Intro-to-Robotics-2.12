import os
from typing import Dict

import cv2
import numpy as np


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


def _draw_tag(dictionary, tag_id: int, size_px: int) -> np.ndarray:
    marker = np.zeros((size_px, size_px), dtype=np.uint8)
    if hasattr(cv2.aruco, "drawMarker"):
        cv2.aruco.drawMarker(dictionary, tag_id, size_px, marker, borderBits=1)
    elif hasattr(cv2.aruco, "generateImageMarker"):
        cv2.aruco.generateImageMarker(dictionary, tag_id, size_px, marker, borderBits=1)
    else:
        raise RuntimeError("OpenCV aruco marker drawing not available. Install opencv-contrib-python.")
    return marker


TAG_FAMILY = "36h11"
TAG_COUNT = 10  # 1..20
TAG_START_ID = 0
TAG_SIZE_PX = 800
TAG_BORDER_PX = 80
TAG_OUT_DIR = "AprilTag single camera/tags"


def main() -> None:
    count = max(1, min(20, int(TAG_COUNT)))
    if TAG_SIZE_PX <= 0 or TAG_BORDER_PX < 0:
        raise ValueError("size-px must be > 0 and border-px must be >= 0")

    dictionary = _get_dictionary(TAG_FAMILY)

    os.makedirs(TAG_OUT_DIR, exist_ok=True)

    for i in range(count):
        tag_id = int(TAG_START_ID) + i
        marker = _draw_tag(dictionary, tag_id, TAG_SIZE_PX)
        if TAG_BORDER_PX > 0:
            marker = cv2.copyMakeBorder(
                marker,
                TAG_BORDER_PX,
                TAG_BORDER_PX,
                TAG_BORDER_PX,
                TAG_BORDER_PX,
                cv2.BORDER_CONSTANT,
                value=255,
            )
        out_path = os.path.join(TAG_OUT_DIR, f"apriltag_{TAG_FAMILY}_id{tag_id}.png")
        ok = cv2.imwrite(out_path, marker)
        if not ok:
            raise RuntimeError(f"Failed to write output image: {out_path}")
        print(f"Saved: {out_path}")

    print("\nTip: print at 100% scale and measure the black square width for tag_size_m.")


if __name__ == "__main__":
    main()
