"""Core fisheye undistortion logic using OpenCV.

Provides the Undistorter class that wraps a single camera's calibration
parameters and applies cv2.fisheye.undistortImage to input images.
"""

import numpy as np
import cv2
from PIL import Image


class Undistorter:
    def __init__(self, camera_matrix, dist_coeffs, name="camera"):
        self._K = camera_matrix
        self._D = dist_coeffs
        self.name = name

    @property
    def camera_matrix(self):
        return self._K

    @property
    def distortion_coefficients(self):
        return self._D

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        return cv2.fisheye.undistortImage(
            image, self._K, self._D, Knew=self._K, new_size=(w, h)
        )

    def undistort_path(self, input_path: str) -> np.ndarray:
        with Image.open(input_path) as pil_img:
            arr = np.array(pil_img.convert("RGB"))
        return self.undistort_image(arr)
