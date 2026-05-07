"""Camera calibration parameters for dual fisheye camera setup.

Both cameras are Fisheye type with:
  - Pixel size: 0.00107 × 0.00107 mm
  - Focal length: 6.7 mm (informational — per-camera calibrated f is used)
  - Image resolution: 5984 × 5984 px
"""

import numpy as np

PIXEL_SIZE_MM = 0.00107
IMAGE_WIDTH = 5984
IMAGE_HEIGHT = 5984
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)


def _make_camera_matrix(f_mm, cx_mm, cy_mm, image_size):
    """Build OpenCV camera matrix from mm-unit parameters.

    Converts focal length and principal point from mm to pixels
    using the sensor pixel size.
    """
    w, h = image_size
    fx = fy = f_mm / PIXEL_SIZE_MM
    cx = w / 2 + cx_mm / PIXEL_SIZE_MM
    cy = h / 2 + cy_mm / PIXEL_SIZE_MM
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def _make_distortion_vector(k1, k2, k3, k4):
    return np.array([k1, k2, k3, k4], dtype=np.float64)


# ── Lensa Belakang (Back — opposite side from screen) ──────────────

BELAKANG_PARAMS = {
    "name": "Belakang (Back)",
    "f_mm": 1.691123,
    "cx_mm": 0.207935,
    "cy_mm": -0.150310,
    "k1": 0.108703,
    "k2": -0.0671048,
    "k3": 0.0257648,
    "k4": -0.00455304,
    "p1": -0.00105471,
    "p2": 0.000209846,
    "b1": -0.54566362,
    "b2": -0.000022125139,
}

BELAKANG_K = _make_camera_matrix(
    BELAKANG_PARAMS["f_mm"],
    BELAKANG_PARAMS["cx_mm"],
    BELAKANG_PARAMS["cy_mm"],
    IMAGE_SIZE,
)

BELAKANG_D = _make_distortion_vector(
    BELAKANG_PARAMS["k1"],
    BELAKANG_PARAMS["k2"],
    BELAKANG_PARAMS["k3"],
    BELAKANG_PARAMS["k4"],
)


# ── Lensa Depan (Front — screen side) ──────────────────────────────

DEPAN_PARAMS = {
    "name": "Depan (Front)",
    "f_mm": 1.68838418,
    "cx_mm": -0.631575,
    "cy_mm": 0.137446,
    "k1": 0.109074,
    "k2": -0.067255,
    "k3": 0.0265029,
    "k4": -0.00479335,
    "p1": 0.0000402251,
    "p2": -0.00054546,
    "b1": -0.55914669,
    "b2": -0.00026318041,
}

DEPAN_K = _make_camera_matrix(
    DEPAN_PARAMS["f_mm"],
    DEPAN_PARAMS["cx_mm"],
    DEPAN_PARAMS["cy_mm"],
    IMAGE_SIZE,
)

DEPAN_D = _make_distortion_vector(
    DEPAN_PARAMS["k1"],
    DEPAN_PARAMS["k2"],
    DEPAN_PARAMS["k3"],
    DEPAN_PARAMS["k4"],
)
