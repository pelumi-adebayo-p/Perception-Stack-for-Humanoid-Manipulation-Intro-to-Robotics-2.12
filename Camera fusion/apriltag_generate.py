import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an AprilTag image for printing.")
    parser.add_argument("--family", default="36h11", help="AprilTag family: 36h11, 36h10, 25h9, 16h5")
    parser.add_argument("--tag-id", type=int, default=0, help="Tag ID within the family")
    parser.add_argument("--size-px", type=int, default=800, help="Marker size in pixels (square)")
    parser.add_argument("--border-px", type=int, default=80, help="White margin around the tag (pixels)")
    parser.add_argument("--out", default="apriltag_36h11_id0.png", help="Output path (.png recommended)")
    args = parser.parse_args()

    if args.size_px <= 0 or args.border_px < 0:
        raise ValueError("size-px must be > 0 and border-px must be >= 0")

    dictionary = _get_dictionary(args.family)

    # Create the marker image (black/white)
    marker = np.zeros((args.size_px, args.size_px), dtype=np.uint8)
    if hasattr(cv2.aruco, "drawMarker"):
        cv2.aruco.drawMarker(dictionary, args.tag_id, args.size_px, marker, borderBits=1)
    elif hasattr(cv2.aruco, "generateImageMarker"):
        cv2.aruco.generateImageMarker(dictionary, args.tag_id, args.size_px, marker, borderBits=1)
    else:
        raise RuntimeError(
            "Your OpenCV build does not include ArUco marker drawing. "
            "Install opencv-contrib-python."
        )

    # Add a white border for printing clarity
    if args.border_px > 0:
        marker = cv2.copyMakeBorder(
            marker,
            args.border_px,
            args.border_px,
            args.border_px,
            args.border_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    ok = cv2.imwrite(args.out, marker)
    if not ok:
        raise RuntimeError(f"Failed to write output image: {args.out}")

    print(f"Saved AprilTag {args.family} id={args.tag_id} to: {args.out}")
    print("Tip: print at 100% scale and measure the black square size for tag_size_m.")


if __name__ == "__main__":
    main()
