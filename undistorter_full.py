"""Fisheye undistortion using full camera model: radial + tangential + affine.

Extends the standard cv2.fisheye model (k1-k4 only) with:
  - Tangential distortion (p1, p2)
  - Affine/sensor misalignment correction (b1, b2)

Since OpenCV's cv2.fisheye only supports 4-element D vectors, this module
builds a custom remap (map_x, map_y) using numpy and applies it via cv2.remap.
"""

import numpy as np
import cv2
from PIL import Image


class FullUndistorter:
    """Undistorter using the complete fisheye model.

    Forward projection (undistorted normalized → distorted pixel):
        normalize → radial (θ_d) → tangential → affine → pixel
    """

    def __init__(self, camera_matrix, dist_coeffs, tangential, affine, name="camera"):
        self._K = camera_matrix.astype(np.float64)
        self._radial = np.asarray(dist_coeffs, dtype=np.float64)   # [k1,k2,k3,k4]
        self._tangential = np.asarray(tangential, dtype=np.float64) # [p1,p2]
        self._affine = np.asarray(affine, dtype=np.float64)         # [b1,b2]
        self.name = name
        self._map = None
        self._map_shape = None

    # -- public properties ------------------------------------------------

    @property
    def camera_matrix(self):
        return self._K

    @property
    def radial_coefficients(self):
        return self._radial

    @property
    def tangential_coefficients(self):
        return self._tangential

    @property
    def affine_parameters(self):
        return self._affine

    # -- remap building ---------------------------------------------------

    def _build_remap(self, h, w):
        """Build forward remap for an (h, w) output image.

        For each output pixel (undistorted pinhole), compute where it
        samples in the distorted fisheye image.
        """
        fx = self._K[0, 0]
        fy = self._K[1, 1]
        cx = self._K[0, 2]
        cy = self._K[1, 2]
        k1, k2, k3, k4 = self._radial
        p1, p2 = self._tangential
        b1, b2 = self._affine

        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float64)

        # normalize to pinhole camera coordinates
        x_norm = (x_grid - cx) / fx
        y_norm = (y_grid - cy) / fy

        # ---- radial (θ_d polynomial) ----
        r = np.sqrt(x_norm**2 + y_norm**2)
        theta = np.arctan(r)
        theta_d = theta * (1 + k1*theta**2 + k2*theta**4 + k3*theta**6 + k4*theta**8)
        with np.errstate(invalid="ignore"):
            scale = np.where(r > 1e-10, theta_d / r, 1.0)
        x_rad = x_norm * scale
        y_rad = y_norm * scale

        # ---- tangential (applied after radial, in normalized space) ----
        r2 = x_rad**2 + y_rad**2
        x_tan = x_rad + (2 * p1 * x_rad * y_rad + p2 * (r2 + 2 * x_rad**2))
        y_tan = y_rad + (p1 * (r2 + 2 * y_rad**2) + 2 * p2 * x_rad * y_rad)

        # ---- affine (sensor-level shear/stretch) ----
        x_aff = (1 + b1) * x_tan + b2 * y_tan
        y_aff = y_tan

        # project to source pixel coordinates
        map_x = fx * x_aff + cx
        map_y = fy * y_aff + cy

        self._map = (map_x.astype(np.float32), map_y.astype(np.float32))
        self._map_shape = (h, w)

    def _ensure_remap(self, h, w):
        if self._map is None or self._map_shape != (h, w):
            self._build_remap(h, w)

    # -- public API -------------------------------------------------------

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Undistort a single image (H×W×3 numpy array)."""
        h, w = image.shape[:2]
        self._ensure_remap(h, w)
        return cv2.remap(image, self._map[0], self._map[1],
                         interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def undistort_path(self, input_path: str) -> np.ndarray:
        """Load image from path, undistort, return numpy array."""
        with Image.open(input_path) as pil_img:
            arr = np.array(pil_img.convert("RGB"))
        return self.undistort_image(arr)
