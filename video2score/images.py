"""Image I/O helpers. `cv2.imread`/`imwrite` fail on non-ASCII (e.g., Chinese) paths by returning None/False, so this bypasses OpenCV's filename layer."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_gray(path: Path | str) -> np.ndarray | None:
    """Read an image as grayscale. Returns None if missing or corrupted, matching `cv2.imread`."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def write_image(path: Path | str, image: np.ndarray) -> None:
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise ValueError(f"编码图片失败：{path}")
    data.tofile(str(path))
