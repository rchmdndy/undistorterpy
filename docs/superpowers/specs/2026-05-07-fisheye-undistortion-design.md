# Fisheye Image Undistortion Tool

**Date**: 2026-05-07
**Project**: photo_flatter
**Language**: Python 3.10+
**Runtime**: venv + requirements.txt

## Overview

A CLI tool that batch-processes fisheye-distorted images from a dual-camera setup, applying calibrated undistortion parameters to produce corrected output images. The tool runs as a standalone Python script with a `venv` environment (`opencv-python`, `numpy`, `Pillow`).

## Camera Parameters

Two calibrated fisheye cameras with these shared specs:

| Property | Value | Used In |
|---|---|---|---|
| Camera type | Fisheye | Informational |
| Pixel size | 0.00107 × 0.00107 mm | Algorithm — converts f/cx/cy from mm to pixels |
| Focal length | 6.7 mm | Informational (per-camera calibrated `f` used instead) |
| Image resolution | 5984 × 5984 px | Algorithm — computes cx/cy pixel position and output dimensions |

### Lensa Depan (Front — screen side)

| Param | Value (mm) |
|---|---|
| f | 1.68838418 |
| cx | -0.631575 |
| cy | 0.137446 |
| k1 | 0.109074 |
| k2 | -0.067255 |
| k3 | 0.0265029 |
| k4 | -0.00479335 |
| p1 | 0.0000402251 |
| p2 | -0.00054546 |
| b1 | -0.55914669 |
| b2 | -0.00026318 |

### Lensa Belakang (Back — opposite screen)

| Param | Value (mm) |
|---|---|
| f | 1.691123 |
| cx | 0.207935 |
| cy | -0.150310 |
| k1 | 0.108703 |
| k2 | -0.0671048 |
| k3 | 0.0257648 |
| k4 | -0.00455304 |
| p1 | -0.00105471 |
| p2 | 0.000209846 |
| b1 | -0.54566362 |
| b2 | -0.000022125 |

Parameters stored in `calibrations.py` as a typed dict for easy tweaking.

## Project Structure

```
photo_flatter/
├── undistort.py              # CLI entry point
├── calibrations.py           # Camera parameter data
├── undistorter.py            # Core undistortion logic
├── requirements.txt          # opencv-python, numpy, Pillow
├── images_input/
│   ├── top/                  # Depan (Front) images
│   └── bottom/               # Belakang (Back) images
└── images_output/
    ├── top/
    └── bottom/
```

## CLI Interface

```bash
# Default — process images_input/ → images_output/
python undistort.py

# Custom paths
python undistort.py --input images_input --output images_output

# Dry run (preview without processing)
python undistort.py --dry-run
```

- Defaults: `--input images_input`, `--output images_output`
- Reads all `.jpg`, `.jpeg`, `.png` from `input/top/` and `input/bottom/`
- Applies correct camera params automatically via folder name
- Writes same-format output to `output/top/` and `output/bottom/`
- Shows a progress bar during batch processing
- Creates output directories if they don't exist

## Undistortion Algorithm

### 1. Parameter Conversion (mm → pixels)

```
fx = fy = f_mm / 0.00107
cx = cx_mm / 0.00107 + (width / 2)
cy = cy_mm / 0.00107 + (height / 2)
```

Where `width = height = 5984`.

### 2. Camera Matrix

```
K = [[fx,   0, cx],
     [ 0,  fy, cy],
     [ 0,   0,  1]]
```

Distortion vector: `D = [k1, k2, k3, k4]`

### 3. Fisheye Undistortion via OpenCV

```python
K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
    K, D, (width, height), np.eye(3), balance=1.0
)
mapx, mapy = cv2.fisheye.initUndistortRectifyMap(
    K, D, np.eye(3), K_new, (width, height), cv2.CV_32FC1
)
undistorted = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
```

- `balance=1.0` — retains maximum field of view (default; configurable)
- Bilinear interpolation for remapping
- The remap table is computed once per camera, then applied to all images

### 4. Extended Correction (Phase 2)

OpenCV's `cv2.fisheye` module uses only k1-k4. If visible tangential distortion remains after Phase 1, a secondary correction applies the p1, p2 parameters using the pinhole tangential model to clean up residual distortion.

## Error Handling

- Missing input directory → clear error message, exit
- Unsupported file type → skip with a warning
- Corrupted image file → skip with a warning, continue
- Output directory creation failure → error message, exit
- Progress through batch is robust — one bad file doesn't stop the batch

## Non-Goals

- No GUI or interactive preview
- No video processing
- No camera calibration itself — assumes pre-calibrated parameters
- No parallel/multi-threaded processing (sequential batch is fast enough for <100 images)

## Future Options

- Expose `balance` parameter as a CLI flag for FOV control
- Add support for additional distortion models
- Add EXIF metadata copying to output images
